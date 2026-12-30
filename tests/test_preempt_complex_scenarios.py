"""Complex Real-World Stress Suite (S1..S10) for Event-Driven Transparent GPU Borrowing.

Zero `unittest.mock` standing in for SUT:
- Cross-platform complex tests run on BOTH Windows and Linux CI.
- Linux OS stress tests compile REAL `librexp_gpu_gate.so` (`-Wall -Wextra -Werror`) +
  REAL `libcomplex_cuda_driver.so` + REAL C/pthreads/fork harness and run REAL
  `PreemptDaemon` (`rexp-preemptd`), REAL Unix sockets (`SO_PEERCRED`), REAL `bash`
  Slurm hooks, REAL `SingleGpuDrainGuard` + Slurm shim, and REAL Hub HTTP/MCP server.
"""
from __future__ import annotations

import concurrent.futures
import http.client
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from rexp.hub.http_api import make_hub_server
from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.schedulers.drain_guard import SingleGpuDrainGuard
from rexp.hub.plugins.schedulers.slurm import SlurmSchedulerPlugin
from rexp.preempt.daemon import PreemptDaemon, control_request
from rexp.preempt.gate_build import compile_gate_library
from rexp.preempt.guard import check_memory_headroom
from rexp.preempt.models import BorrowJobState, GpuPreemptState, PreemptConfig
from rexp.preempt.monitor import IdleCycleTracker
from rexp.preempt.shm import (
    REXP_STATE_ACTIVE,
    REXP_STATE_LENT_OWNER,
    create_shm_file,
    read_shm,
    write_shm_state,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

_COMPLEX_DRIVER_C = r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>

static atomic_int g_init_done = 0;

int cuInit(unsigned int flags) {
    (void)flags;
    atomic_store(&g_init_done, 1);
    return 0;
}

int cuDevicePrimaryCtxRetain(void **pctx, int dev) {
    if (pctx) *pctx = (void *)(uintptr_t)(0x1000u + (unsigned int)dev);
    return 0;
}

int cuCtxGetDevice(int *device) {
    if (device) *device = 0;
    return 0;
}

int cuCtxSynchronize(void) {
    return 0;
}

int cuStreamSynchronize(void *hStream) {
    return (int)((uintptr_t)hStream & 0xFFu);
}

int cuEventSynchronize(void *hEvent) {
    return (int)((uintptr_t)hEvent & 0xFFu);
}

int cuLaunchKernel(
    void *f,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int shm, void *stream, void **params, void **extra) {
    (void)f; (void)shm; (void)stream; (void)params; (void)extra;
    return (int)((gx + gy + gz + bx + by + bz) & 0xFFu);
}

int cuMemcpyHtoDAsync_v2(uint64_t dst, const void *src, size_t nbytes, void *stream) {
    (void)dst; (void)stream;
    if (!src || nbytes == 0) return 1;
    const uint8_t *p = (const uint8_t *)src;
    uint32_t acc = 0;
    for (size_t i = 0; i < nbytes; ++i) acc += p[i];
    return (int)(acc & 0x7FFFFFFFu);
}

int cuMemAllocManaged(uint64_t *dptr, size_t bytesize, unsigned int flags) {
    (void)bytesize; (void)flags;
    if (dptr) *dptr = 0xfeedfaceULL;
    return 0;
}

int cuIpcGetMemHandle(void *pHandle, uint64_t dptr) {
    (void)dptr;
    if (pHandle) memset(pHandle, 0x5A, 64);
    return 0;
}

typedef struct { char internal[128]; } test_nccl_uid_t;
int ncclCommInitRank(void **comm, int nranks, test_nccl_uid_t commId, int rank) {
    (void)nranks; (void)commId; (void)rank;
    if (comm) *comm = (void *)(uintptr_t)0x9001u;
    return 0;
}

int cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *symbolStatus);

int cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags) {
    return cuGetProcAddress_v2(symbol, pfn, cudaVersion, flags, NULL);
}

int cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *symbolStatus) {
    (void)flags;
    if (!symbol || !pfn) return 1;
    if (symbolStatus) *symbolStatus = 0;
    if (strcmp(symbol, "cuGetProcAddress") == 0) {
        *pfn = (cudaVersion >= 12000) ? (void *)cuGetProcAddress_v2 : (void *)cuGetProcAddress;
        return 0;
    }
    if (strcmp(symbol, "cuGetProcAddress_v2") == 0) { *pfn = (void *)cuGetProcAddress_v2; return 0; }
    if (strcmp(symbol, "cuInit") == 0) { *pfn = (void *)cuInit; return 0; }
    if (strcmp(symbol, "cuDevicePrimaryCtxRetain") == 0) { *pfn = (void *)cuDevicePrimaryCtxRetain; return 0; }
    if (strcmp(symbol, "cuCtxGetDevice") == 0) { *pfn = (void *)cuCtxGetDevice; return 0; }
    if (strcmp(symbol, "cuCtxSynchronize") == 0) { *pfn = (void *)cuCtxSynchronize; return 0; }
    if (strcmp(symbol, "cuStreamSynchronize") == 0) { *pfn = (void *)cuStreamSynchronize; return 0; }
    if (strcmp(symbol, "cuEventSynchronize") == 0) { *pfn = (void *)cuEventSynchronize; return 0; }
    if (strcmp(symbol, "cuLaunchKernel") == 0) { *pfn = (void *)cuLaunchKernel; return 0; }
    if (strcmp(symbol, "cuMemcpyHtoDAsync_v2") == 0) { *pfn = (void *)cuMemcpyHtoDAsync_v2; return 0; }
    if (strcmp(symbol, "cuMemAllocManaged") == 0) { *pfn = (void *)cuMemAllocManaged; return 0; }
    if (strcmp(symbol, "cuIpcGetMemHandle") == 0) { *pfn = (void *)cuIpcGetMemHandle; return 0; }
    return 500;
}
"""

_COMPLEX_HARNESS_C = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

typedef int (*gpa_v2_fn)(const char *, void **, int, uint64_t, int *);
typedef int (*cu_init_fn)(unsigned int);
typedef int (*cu_retain_fn)(void **, int);
typedef int (*cu_get_dev_fn)(int *);
typedef int (*cu_stream_sync_fn)(void *);
typedef int (*cu_event_sync_fn)(void *);
typedef int (*cu_launch_fn)(
    void *, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, void *, void **, void **);
typedef int (*cu_htod_async_fn)(uint64_t, const void *, size_t, void *);
typedef int (*cu_ipc_get_fn)(void *, uint64_t);
typedef int (*cu_uvm_fn)(uint64_t *, size_t, unsigned int);

static volatile sig_atomic_t g_usr1_count = 0;
static void on_usr1(int sig) { (void)sig; g_usr1_count++; }

typedef struct {
    int tid;
    pthread_barrier_t *barrier;
    cu_stream_sync_fn fn_stream;
    cu_event_sync_fn fn_event;
    cu_launch_fn fn_launch;
    cu_get_dev_fn fn_dev;
    int ok;
} S4Arg;

static void *s4_worker(void *raw) {
    S4Arg *a = (S4Arg *)raw;
    pthread_barrier_wait(a->barrier);
    int kind = a->tid % 4;
    if (kind == 0) {
        int rc = a->fn_stream((void *)(uintptr_t)(0x10 + a->tid));
        a->ok = (rc == (0x10 + a->tid));
    } else if (kind == 1) {
        int rc = a->fn_event((void *)(uintptr_t)(0x20 + a->tid));
        a->ok = (rc == (0x20 + a->tid));
    } else if (kind == 2) {
        int rc = a->fn_launch(NULL, 1, 2, 3, 4, 5, (unsigned int)a->tid, 0, NULL, NULL, NULL);
        a->ok = (rc == (1 + 2 + 3 + 4 + 5 + a->tid));
    } else {
        int dev = -1;
        int rc = a->fn_dev(&dev);
        a->ok = (rc == 0 && dev == 0);
    }
    return NULL;
}

static void wait_for_usr1(int target) {
    while (g_usr1_count < target) {
        usleep(10000);
    }
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *drv = argv[1];
    const char *mode = argv[2];

    void *lib = dlopen(drv, RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 3; }

    gpa_v2_fn gpa0 = (gpa_v2_fn)dlsym(lib, "cuGetProcAddress_v2");
    if (!gpa0) return 4;
    void *inner = NULL;
    int st = 0;
    if (gpa0("cuGetProcAddress", &inner, 12000, 0, &st) != 0 || !inner) return 5;
    gpa_v2_fn gpa = (gpa_v2_fn)inner;

    void *p_init = NULL, *p_ret = NULL, *p_dev = NULL, *p_ss = NULL, *p_es = NULL, *p_lk = NULL, *p_htod = NULL, *p_ipc = NULL, *p_uvm = NULL;
    if (gpa("cuInit", &p_init, 12000, 0, &st) != 0) return 6;
    if (gpa("cuDevicePrimaryCtxRetain", &p_ret, 12000, 0, &st) != 0) return 7;
    if (gpa("cuCtxGetDevice", &p_dev, 12000, 0, &st) != 0) return 8;
    if (gpa("cuStreamSynchronize", &p_ss, 12000, 0, &st) != 0) return 9;
    if (gpa("cuEventSynchronize", &p_es, 12000, 0, &st) != 0) return 10;
    if (gpa("cuLaunchKernel", &p_lk, 12000, 0, &st) != 0) return 11;
    if (gpa("cuMemcpyHtoDAsync_v2", &p_htod, 12000, 0, &st) != 0) return 12;
    if (gpa("cuIpcGetMemHandle", &p_ipc, 12000, 0, &st) != 0) return 13;
    if (gpa("cuMemAllocManaged", &p_uvm, 12000, 0, &st) != 0) return 14;
    void *p_nccl = dlsym(lib, "ncclCommInitRank");
    (void)p_nccl;

    cu_init_fn fn_init = (cu_init_fn)p_init;
    cu_retain_fn fn_ret = (cu_retain_fn)p_ret;
    cu_get_dev_fn fn_dev = (cu_get_dev_fn)p_dev;
    cu_stream_sync_fn fn_ss = (cu_stream_sync_fn)p_ss;
    cu_event_sync_fn fn_es = (cu_event_sync_fn)p_es;
    cu_launch_fn fn_lk = (cu_launch_fn)p_lk;
    cu_htod_async_fn fn_htod = (cu_htod_async_fn)p_htod;
    cu_ipc_get_fn fn_ipc = (cu_ipc_get_fn)p_ipc;
    (void)p_uvm;

    signal(SIGUSR1, on_usr1);

    if (strcmp(mode, "s1_owner") == 0) {
        int cycles = (argc >= 4) ? atoi(argv[3]) : 3;
        if (fn_init(0) != 0) return 20;
        uint64_t checksum = 0;
        for (int c = 1; c <= cycles; ++c) {
            printf("OWNER_IDLE %d\n", c);
            fflush(stdout);
            wait_for_usr1(c);
            int dev = -1;
            if (fn_dev(&dev) != 0 || dev != 0) return 21;
            int lk = fn_lk(NULL, (unsigned int)c, 2, 3, 4, 5, 6, 0, NULL, NULL, NULL);
            if (lk != (c + 20)) return 22;
            checksum += (uint64_t)(c * 100 + lk);
            printf("OWNER_CYCLE_DONE %d checksum=%llu\n", c, (unsigned long long)checksum);
            fflush(stdout);
        }
        printf("OWNER_ALL_DONE checksum=%llu\n", (unsigned long long)checksum);
        fflush(stdout);
        return 0;
    }

    if (strcmp(mode, "s1_borrower") == 0) {
        int steps = (argc >= 4) ? atoi(argv[3]) : 18;
        uint64_t checksum = 0;
        printf("BORR_READY pid=%d\n", (int)getpid());
        fflush(stdout);
        for (int s = 1; s <= steps; ++s) {
            int dev = -1;
            if (fn_dev(&dev) != 0 || dev != 0) return 25;
            checksum += (uint64_t)(s * 7);
            printf("BORR_STEP %d checksum=%llu\n", s, (unsigned long long)checksum);
            fflush(stdout);
            usleep(60000);
        }
        printf("BORR_DONE checksum=%llu\n", (unsigned long long)checksum);
        fflush(stdout);
        return 0;
    }

    if (strcmp(mode, "s3_fork_async") == 0) {
        uint8_t buf[64];
        uint32_t expected_sum = 0;
        for (int i = 0; i < 64; ++i) {
            buf[i] = (uint8_t)(i + 1);
            expected_sum += buf[i];
        }
        /* Fork 4 worker children (simulating PyTorch DataLoader num_workers=4) */
        pid_t kids[4];
        for (int w = 0; w < 4; ++w) {
            pid_t pid = fork();
            if (pid == 0) {
                /* Child resolves via dlsym and runs harmless CPU work without deadlocking gate mutex */
                void *sym = dlsym(lib, "cuCtxGetDevice");
                usleep(30000);
                _exit(sym != NULL ? 0 : 41);
            }
            kids[w] = pid;
        }
        printf("S3_READY pid=%d\n", (int)getpid());
        fflush(stdout);
        wait_for_usr1(1);

        /* Trigger event-driven reclaim via async HtoD memcpy */
        int got_sum = fn_htod(0x10000ULL, buf, sizeof(buf), NULL);
        if ((uint32_t)got_sum != expected_sum) {
            fprintf(stderr, "async memcpy mismatch got=%d exp=%u\n", got_sum, expected_sum);
            return 31;
        }
        for (int w = 0; w < 4; ++w) {
            int ws = 0;
            waitpid(kids[w], &ws, 0);
            if (!WIFEXITED(ws) || WEXITSTATUS(ws) != 0) return 32;
        }
        /* Also test spawn-style child via system() */
        if (system("true") != 0) return 33;
        printf("S3_OK sum=%d\n", got_sum);
        fflush(stdout);
        return 0;
    }

    if (strcmp(mode, "s4_barrier8") == 0) {
        printf("S4_READY pid=%d\n", (int)getpid());
        fflush(stdout);
        wait_for_usr1(1);

        pthread_barrier_t barrier;
        pthread_barrier_init(&barrier, NULL, 8);
        pthread_t th[8];
        S4Arg args[8];
        for (int i = 0; i < 8; ++i) {
            args[i].tid = i;
            args[i].barrier = &barrier;
            args[i].fn_stream = fn_ss;
            args[i].fn_event = fn_es;
            args[i].fn_launch = fn_lk;
            args[i].fn_dev = fn_dev;
            args[i].ok = 0;
            pthread_create(&th[i], NULL, s4_worker, &args[i]);
        }
        for (int i = 0; i < 8; ++i) {
            pthread_join(th[i], NULL);
            if (!args[i].ok) return 40 + i;
        }
        pthread_barrier_destroy(&barrier);
        printf("S4_OK\n");
        fflush(stdout);
        return 0;
    }

    if (strcmp(mode, "s5_cpu_first_cuinit") == 0) {
        /* Pure CPU phase: has NOT called cuInit yet! */
        printf("S5_CPU_READY pid=%d\n", (int)getpid());
        fflush(stdout);
        wait_for_usr1(1);
        if (fn_init(0) != 0) return 51;
        void *ctx = NULL;
        if (fn_ret(&ctx, 0) != 0 || ctx == NULL) return 52;
        printf("S5_CUINIT_OK\n");
        fflush(stdout);
        return 0;
    }

    if (strcmp(mode, "s8_resolve_then_ipc") == 0) {
        /* Resolved cuMemAllocManaged, cuIpcGetMemHandle, ncclCommInitRank above without calling! */
        printf("S8_RESOLVED pid=%d\n", (int)getpid());
        fflush(stdout);
        wait_for_usr1(1);
        char handle[64];
        memset(handle, 0, sizeof(handle));
        if (fn_ipc(handle, 0x2000ULL) != 0 || handle[0] != 0x5A) return 81;
        printf("S8_IPC_CALLED\n");
        fflush(stdout);
        return 0;
    }

    return 99;
}
"""

_COMPLEX_CKPT_PY = r"""#!/usr/bin/env python3
import json, os, pathlib, sys, time

LOG_PATH = pathlib.Path(os.environ["REXP_CX_CKPT_LOG"])
STATE_PATH = pathlib.Path(os.environ["REXP_CX_CKPT_STATE"])
FAIL_LOCK_PATH = pathlib.Path(os.environ.get("REXP_CX_FAIL_LOCK_FILE", ""))
NOCUDA_PIDS_PATH = pathlib.Path(os.environ.get("REXP_CX_NOCUDA_PIDS_FILE", ""))

args = sys.argv[1:]
action = ""
pid = ""
get_state_flag = False
i = 0
while i < len(args):
    a = args[i]
    if a == "--get-state":
        get_state_flag = True
        i += 1
    elif a == "--action" and i + 1 < len(args):
        action = args[i + 1]
        i += 2
    elif a == "--pid" and i + 1 < len(args):
        pid = args[i + 1]
        i += 2
    else:
        i += 1

if action == "get-state":
    sys.stderr.write("invalid usage: real cuda-checkpoint uses --get-state, not --action get-state\n")
    sys.exit(2)
if get_state_flag:
    action = "get-state"

if not pid.isdigit() or int(pid) <= 0:
    sys.stderr.write(f"invalid pid: {pid!r}\n")
    sys.exit(1)
try:
    os.kill(int(pid), 0)
except OSError as exc:
    sys.stderr.write(f"pid {pid} not alive: {exc}\n")
    sys.exit(1)

state = {}
if STATE_PATH.is_file():
    try:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except Exception:
        state = {}

fail_pids = set()
if str(FAIL_LOCK_PATH) and FAIL_LOCK_PATH.is_file():
    try:
        fail_pids = set(str(x) for x in json.loads(FAIL_LOCK_PATH.read_text(encoding="utf-8")))
    except Exception:
        fail_pids = set()

nocuda_pids = set()
if str(NOCUDA_PIDS_PATH) and NOCUDA_PIDS_PATH.is_file():
    try:
        nocuda_pids = set(str(x) for x in json.loads(NOCUDA_PIDS_PATH.read_text(encoding="utf-8")))
    except Exception:
        nocuda_pids = set()

with open(LOG_PATH, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"ts": time.time(), "action": action, "pid": int(pid)}) + "\n")

if action == "get-state":
    if pid in nocuda_pids:
        print("none")
        sys.exit(0)
    print(state.get(pid, "running"))
    sys.exit(0)

if action == "lock" and pid in fail_pids:
    sys.stderr.write("lock timeout waiting for uncooperative CUDA stream\n")
    sys.exit(124)

if action == "lock":
    state[pid] = "locked"
elif action == "checkpoint":
    state[pid] = "checkpointed"
elif action == "restore":
    state[pid] = "locked"
elif action == "unlock":
    state[pid] = "running"

tmp = STATE_PATH.with_suffix(".tmp")
tmp.write_text(json.dumps(state), encoding="utf-8")
tmp.replace(STATE_PATH)
sys.exit(0)
"""

_COMPLEX_PROBE_PY = r"""#!/usr/bin/env python3
import json, os, pathlib, sys

PROBE_FILE = pathlib.Path(os.environ["REXP_CX_PROBE_JSON"])
data = json.loads(PROBE_FILE.read_text(encoding="utf-8")) if PROBE_FILE.is_file() else {"gpus": [], "procs": []}
joined = " ".join(sys.argv[1:])
if "--query-gpu" in joined:
    for g in data.get("gpus", []):
        uid = g.get("uuid") or f"GPU-CX-{g['index']}"
        print(f"{g['index']}, {g['util']}, {g['memUsedMiB']}, {g['memTotalMiB']}, {uid}")
elif "--query-compute-apps" in joined:
    for p in data.get("procs", []):
        print(f"{p.get('uuid', 'GPU-CX-0')}, {p['pid']}, {p['usedMemoryMiB']}, {p.get('name', 'python')}")
"""

_SLURM_SHIM_PY = r"""
import json, os, pathlib, sys, time

STATE_FILE = pathlib.Path(os.environ["REXP_CX_SLURM_STATE"])

def load():
    if STATE_FILE.is_file():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    now = int(time.time())
    return {
        "nodes": [
            {
                "name": "cx-node-0",
                "hostname": "cx-node-0",
                "state": ["IDLE"],
                "partitions": ["zone-a"],
                "features": ["fp16", "zone-a"],
                "active_features": ["fp16", "zone-a"],
                "cpus": 32,
                "real_memory": 128000,
                "gres": "gpu:v100:2(S:0)",
                "gres_used": "gpu:v100:0(IDX:N/A)",
                "drained_tres": [],
                "boot_time": {"set": True, "infinite": False, "number": now - 1000},
                "slurmd_start_time": {"set": True, "infinite": False, "number": now - 900},
                "version": "26.11.1",
            }
        ],
        "jobs": [],
    }

def save(st):
    STATE_FILE.write_text(json.dumps(st), encoding="utf-8")

cmd = sys.argv[1]
args = sys.argv[2:]
st = load()

if cmd == "scontrol":
    if args[:2] == ["show", "node"] and "--json" in args:
        print(json.dumps({"nodes": st["nodes"], "errors": []}))
        sys.exit(0)
    if args[:1] == ["update"]:
        kv = dict(a.split("=", 1) for a in args[1:] if "=" in a)
        node = next(n for n in st["nodes"] if n["name"] == kv.get("NodeName"))
        if kv.get("State") == "DRAIN_TRES":
            idx = int(kv.get("TresIndex", "0"))
            node["drained_tres"] = [d for d in node["drained_tres"] if int(d["index"]) != idx]
            node["drained_tres"].append({
                "tres_name": "gres/gpu:v100",
                "index": idx,
                "reason": kv.get("Reason", "external_process:unknown"),
                "uuid": f"GPU-CX-{idx}",
            })
        elif kv.get("State") == "RESUME_TRES":
            idx = int(kv.get("TresIndex", "0"))
            node["drained_tres"] = [d for d in node["drained_tres"] if int(d["index"]) != idx]
        save(st)
        sys.exit(0)
if cmd == "squeue" and "--json" in args:
    print(json.dumps({"jobs": st["jobs"], "errors": []}))
    sys.exit(0)
if cmd == "sinfo":
    print("zone-a")
    sys.exit(0)
sys.exit(0)
"""


def _write_exec(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def _write_slurm_shims(bin_dir: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim_py = bin_dir / "slurm_shim.py"
    shim_py.write_text(_SLURM_SHIM_PY, encoding="utf-8")
    for name in ("scontrol", "squeue", "sinfo", "sbatch", "scancel", "sacct"):
        if sys.platform == "win32":
            (bin_dir / f"{name}.cmd").write_text(
                f'@echo off\r\n"{sys.executable}" "{shim_py}" {name} %*\r\n', encoding="utf-8"
            )
        else:
            _write_exec(
                bin_dir / name,
                f'#!/usr/bin/env sh\nexec "{sys.executable}" "{shim_py}" {name} "$@"\n',
            )


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        hdrs = {"Host": f"127.0.0.1:{port}"}
        if headers:
            hdrs.update(headers)
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, (json.loads(data.decode("utf-8")) if data else {})
    finally:
        conn.close()


def _wait_line(proc: subprocess.Popen[str], prefix: str, timeout_s: float = 15.0) -> str:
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
            break
        else:
            time.sleep(0.02)
    raise AssertionError(f"Expected stdout prefix {prefix!r}; seen={seen!r} rc={proc.poll()}")


class TestComplexPreemptScenariosCrossPlatform(unittest.TestCase):
    """Cross-platform complex scenario verification (runs on Windows AND Linux CI)."""

    def test_s1_s2_s7_cycle_adaptation_antithrash_and_large_vram_oom_fuse(self) -> None:
        # S2: 15 realistic noisy DataLoader batches (3-5s idle gaps) -> ZERO lending
        tracker_s2 = IdleCycleTracker(min_idle_s=60.0, swap_amortization_factor=4.0)
        t = 0.0
        lend_count = 0
        for batch in range(15):
            gap = 3.0 + (batch % 3)  # 3s, 4s, 5s
            for dt in range(0, int(gap) + 1):
                if tracker_s2.update(t + dt, util_pct=0.0, vram_mib=6144.0, owner_pid=101).should_lend:
                    lend_count += 1
            t += gap + 1.0
            for dt in range(0, 8, 2):
                if tracker_s2.update(t + dt, util_pct=93.0, vram_mib=6144.0, owner_pid=101).should_lend:
                    lend_count += 1
            t += 8.0
        self.assertEqual(lend_count, 0)

        # S1: 3 periodic epochs (140s idle each) -> adapts threshold after cycle 2, never proactive return
        tracker_s1 = IdleCycleTracker(min_idle_s=60.0, swap_amortization_factor=4.0, reclaim_cooldown_s=10.0)
        vram_mib = 4096.0
        t = 0.0
        thresholds: list[float] = []
        for ep in range(3):
            # GPU active 30s
            tracker_s1.update(t, util_pct=90.0, vram_mib=vram_mib, owner_pid=202)
            t += 30.0
            # CPU idle 140s
            tracker_s1.update(t, util_pct=0.0, vram_mib=vram_mib, owner_pid=202)
            dec = tracker_s1.update(t + 140.0, util_pct=0.0, vram_mib=vram_mib, owner_pid=202)
            self.assertTrue(dec.should_lend)
            thresholds.append(dec.effective_threshold_s)
            t += 140.0
            # Event-driven wake (busy sample completes idle window!)
            tracker_s1.update(t, util_pct=88.0, vram_mib=vram_mib, owner_pid=202)
            tracker_s1.record_reclaim(t)
            t += 15.0
        # Cycle 3 adapted threshold must be strictly lower than Cycle 1 base threshold
        self.assertLess(thresholds[2], thresholds[0])
        self.assertGreaterEqual(thresholds[2], 15.0)

        # S7: Large VRAM (12 GiB & 24 GiB) swap scaling & tight MemAvailable OOM fuse
        est_12g = IdleCycleTracker.estimate_swap_seconds(12288.0)
        est_24g = IdleCycleTracker.estimate_swap_seconds(24576.0)
        self.assertGreater(est_24g, est_12g)
        hr_tight = check_memory_headroom(12288, mem_available_mib=20000, mem_multiplier=1.5, mem_reserve_mib=8192)
        self.assertFalse(hr_tight["ok"])
        self.assertEqual(hr_tight["requiredMiB"], int(1.5 * 12288) + 8192)
        hr_ok = check_memory_headroom(12288, mem_available_mib=28000, mem_multiplier=1.5, mem_reserve_mib=8192)
        self.assertTrue(hr_ok["ok"])

    def test_s6_drain_guard_3_tick_coexistence_with_borrower_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            bin_dir = tmp / "bin"
            _write_slurm_shims(bin_dir)
            state_file = tmp / "slurm.json"
            old_path = os.environ.get("PATH", "")
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{old_path}"
            os.environ["REXP_CX_SLURM_STATE"] = str(state_file)
            try:
                sched = SlurmSchedulerPlugin(log_dir=str(tmp / "logs"))
                store = TelemetryStore(sqlite_path=":memory:")
                try:
                    store.upsert_node({"id": "cx-node-0", "provider": "static-ssh", "slurmNode": "cx-node-0", "os": "linux"})
                    guard = SingleGpuDrainGuard(sched)
                    base_ms = int(time.time() * 1000)
                    for tick in range(3):
                        now_ms = base_ms + tick * 2000
                        store.set_channel_status("cx-node-0", "gpu", {"state": "connected", "error": "", "at": now_ms})
                        store.update_gpus(
                            "cx-node-0",
                            [
                                {"index": 0, "uuid": "GPU-CX-0", "name": "V100", "util": 91, "memUsedMiB": 9500, "memTotalMiB": 32768},
                                {"index": 1, "uuid": "GPU-CX-1", "name": "V100", "util": 0, "memUsedMiB": 0, "memTotalMiB": 32768},
                            ],
                            now_ms=now_ms,
                        )
                        store.update_processes(
                            "cx-node-0",
                            [{"gpuUuid": "GPU-CX-0", "pid": 55555, "name": "python", "usedMemoryMiB": 9500, "user": "borrower"}],
                            now_ms=now_ms,
                        )
                        res = guard.reconcile_all(
                            store,
                            require_fresh=True,
                            max_stale_ms=30_000,
                            now_ms=now_ms + 500,
                            exempt_pids_by_node={"cx-node-0": {55555}},
                        )
                        self.assertEqual(res["results"][0]["actions"], [])
                        self.assertEqual(res["results"][0]["gpuOwners"]["0"]["source"], "preempt_borrower")
                finally:
                    store.close()
            finally:
                os.environ["PATH"] = old_path

    def test_s10_concurrent_hub_http_and_mcp_multi_gpu_queue_stress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv = make_hub_server(
                str(Path(tmp) / "hub"),
                "127.0.0.1",
                0,
                mock_mode=True,
                monitoring_mode="always",
                sqlite_path=":memory:",
            )
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                # Init MCP session
                st, hdrs, _ = _http_json(
                    port,
                    "POST",
                    "/mcp",
                    body={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "s10", "version": "1"}},
                    },
                )
                self.assertEqual(st, 200)
                m_hdrs = {"Mcp-Session-Id": hdrs["mcp-session-id"], "MCP-Protocol-Version": "2025-03-26"}

                # Submit 6 borrow jobs concurrently (3 REST + 3 MCP) alongside concurrent status/log readers
                submitted_ids: list[str] = []

                def _submit_one(idx: int) -> str:
                    if idx % 2 == 0:
                        s, _, b = _http_json(
                            port,
                            "POST",
                            "/api/preemption/borrow",
                            body={"name": f"s10-rest-{idx}", "command": f"echo {idx}", "autoRequeue": True},
                        )
                        self.assertEqual(s, 200)
                        return b["data"]["borrowId"]
                    s, _, b = _http_json(
                        port,
                        "POST",
                        "/mcp",
                        body={
                            "jsonrpc": "2.0",
                            "id": 100 + idx,
                            "method": "tools/call",
                            "params": {
                                "name": "preemption_submit_borrow",
                                "arguments": {"name": f"s10-mcp-{idx}", "command": f"echo {idx}", "auto_requeue": True},
                            },
                        },
                        headers=m_hdrs,
                    )
                    self.assertEqual(s, 200)
                    self.assertFalse(b["result"]["isError"])
                    return json.loads(b["result"]["content"][0]["text"])["data"]["borrowId"]

                with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                    futs = [pool.submit(_submit_one, i) for i in range(6)]
                    reader_futs = [pool.submit(_http_json, port, "GET", "/api/preemption/status") for _ in range(4)]
                    for f in futs:
                        submitted_ids.append(f.result())
                    for rf in reader_futs:
                        rs, _, rb = rf.result()
                        self.assertEqual(rs, 200)
                        self.assertTrue(rb["ok"])

                self.assertEqual(len(set(submitted_ids)), 6)

                # Verify logs readable and cancel all 6 cleanly via mixed REST + MCP
                for idx, bid in enumerate(submitted_ids):
                    ls, _, lb = _http_json(port, "GET", f"/api/preemption/borrow/{bid}/logs?lines=20")
                    self.assertEqual(ls, 200)
                    self.assertIn(bid, lb["data"]["content"])
                    if idx % 2 == 0:
                        cs, _, cb = _http_json(port, "POST", f"/api/preemption/borrow/{bid}/cancel", body={})
                        self.assertEqual(cs, 200)
                        self.assertEqual(cb["data"]["state"], "CANCELLED")
                    else:
                        cs, _, cb = _http_json(
                            port,
                            "POST",
                            "/mcp",
                            body={
                                "jsonrpc": "2.0",
                                "id": 200 + idx,
                                "method": "tools/call",
                                "params": {"name": "preemption_cancel_borrow", "arguments": {"borrow_id": bid, "confirm": True}},
                            },
                            headers=m_hdrs,
                        )
                        self.assertEqual(cs, 200)
                        self.assertFalse(cb["result"]["isError"])
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=3.0)


@unittest.skipUnless(
    sys.platform == "linux" and bool(shutil.which("gcc")),
    "Linux + gcc required for real C LD_PRELOAD / SO_PEERCRED complex stress suite",
)
class TestComplexPreemptScenariosLinuxOS(unittest.TestCase):
    """Full 10-scenario real-process Linux CI stress suite (ZERO SUT mocks)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._build_tmp = tempfile.TemporaryDirectory(prefix="rexp-cx-build-")
        cls.build_dir = Path(cls._build_tmp.name)
        cls.gate_so = compile_gate_library(cls.build_dir / "librexp_gpu_gate.so")

        drv_c = cls.build_dir / "complex_cuda_driver.c"
        drv_c.write_text(_COMPLEX_DRIVER_C, encoding="utf-8")
        cls.driver_so = cls.build_dir / "libcomplex_cuda_driver.so"
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror", str(drv_c), "-o", str(cls.driver_so)],
            check=True,
        )

        har_c = cls.build_dir / "complex_harness.c"
        har_c.write_text(_COMPLEX_HARNESS_C, encoding="utf-8")
        cls.harness_bin = cls.build_dir / "complex_harness"
        subprocess.run(
            ["gcc", "-O2", "-Wall", "-Wextra", "-Werror", str(har_c), "-o", str(cls.harness_bin), "-ldl", "-lpthread"],
            check=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._build_tmp.cleanup()

    def setUp(self) -> None:
        self._saved_environ = os.environ.copy()

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._saved_environ)

    def _setup_daemon_env(
        self,
        tmp: Path,
        *,
        gpus: list[int] | None = None,
        min_idle_s: float = 1.0,
        poll_interval_s: float = 0.2,
        mem_avail_kib: int = 98304000,
        mem_reserve_mib: int = 1024,
        swap_factor: float = 1.0,
    ) -> dict[str, Path | PreemptConfig]:
        gpu_list = gpus if gpus is not None else [0]
        ckpt_log = tmp / "ckpt.jsonl"
        ckpt_state = tmp / "ckpt_state.json"
        fail_lock = tmp / "fail_lock.json"
        nocuda_pids = tmp / "nocuda_pids.json"
        probe_json = tmp / "probe.json"
        meminfo = tmp / "meminfo"

        ckpt_log.write_text("", encoding="utf-8")
        fail_lock.write_text("[]", encoding="utf-8")
        nocuda_pids.write_text("[]", encoding="utf-8")
        probe_json.write_text(
            json.dumps(
                {
                    "gpus": [
                        {"index": g, "util": 0, "memUsedMiB": 2048, "memTotalMiB": 32768, "uuid": f"GPU-CX-{g}"}
                        for g in gpu_list
                    ],
                    "procs": [],
                }
            ),
            encoding="utf-8",
        )
        meminfo.write_text(f"MemTotal: 131072000 kB\nMemAvailable: {mem_avail_kib} kB\n", encoding="utf-8")

        ckpt_bin = _write_exec(tmp / "fake-cuda-checkpoint", _COMPLEX_CKPT_PY)
        probe_bin = _write_exec(tmp / "fake-gpu-probe", _COMPLEX_PROBE_PY)

        os.environ["REXP_CX_CKPT_LOG"] = str(ckpt_log)
        os.environ["REXP_CX_CKPT_STATE"] = str(ckpt_state)
        os.environ["REXP_CX_FAIL_LOCK_FILE"] = str(fail_lock)
        os.environ["REXP_CX_NOCUDA_PIDS_FILE"] = str(nocuda_pids)
        os.environ["REXP_CX_PROBE_JSON"] = str(probe_json)

        cfg = PreemptConfig(
            node_id="cx-node-0",
            slurm_node="cx-node-0",
            enabled_gpus=gpu_list,
            min_idle_s=min_idle_s,
            poll_interval_s=poll_interval_s,
            swap_amortization_factor=swap_factor,
            reclaim_cooldown_s=0.05,
            mem_reserve_mib=mem_reserve_mib,
            mem_multiplier=1.5,
            cuda_checkpoint_bin=str(ckpt_bin),
            gate_lib_path=str(self.gate_so),
            gpu_probe_bin=str(probe_bin),
            runtime_dir=str(tmp / "run"),
            state_db_path=str(tmp / "state.db"),
            borrow_log_dir=str(tmp / "logs"),
            use_systemd_scope=False,
            meminfo_path=str(meminfo),
        )
        return {
            "cfg": cfg,
            "ckpt_log": ckpt_log,
            "fail_lock": fail_lock,
            "nocuda_pids": nocuda_pids,
            "probe_json": probe_json,
            "meminfo": meminfo,
        }

    def test_s1_multicycle_periodic_train_cpu_and_3x_borrower_freeze_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            env_objs = self._setup_daemon_env(tmp, min_idle_s=60.0, poll_interval_s=60.0, swap_factor=4.0)
            cfg: PreemptConfig = env_objs["cfg"]  # type: ignore[assignment]
            daemon = PreemptDaemon(cfg)
            daemon.start()
            owner_proc = None
            try:
                owner_shm = tmp / "run" / "shm" / "s1_owner.shm"
                create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
                owner_proc = subprocess.Popen(
                    [str(self.harness_bin), str(self.driver_so), "s1_owner", "3"],
                    env={
                        **os.environ,
                        "LD_PRELOAD": str(self.gate_so),
                        "REXP_GATE_SHM": str(owner_shm),
                        "REXP_GATE_SOCK": str(cfg.gate_socket_path),
                    },
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                daemon.register_owner(
                    job_id="s1-owner",
                    gpu_index=0,
                    uid=os.getuid(),
                    pid=owner_proc.pid,
                    gpu_count=1,
                    shm_path=str(owner_shm),
                )
                # Submit long-running deterministic Borrower (30 steps)
                sub = daemon.submit_borrow(
                    {"name": "s1-borrower", "command": f"{self.harness_bin} {self.driver_so} s1_borrower 24", "gpuIndex": 0}
                )
                bid = sub["borrowId"]

                # Simulate 3 consecutive periodic cycles (120s idle each) -> tracker adapts on cycle 3!
                sim_t = time.monotonic() + 10.0
                tracker = daemon._trackers[0]
                for cycle in range(1, 4):
                    _wait_line(owner_proc, f"OWNER_IDLE {cycle}")
                    tracker.update(sim_t, util_pct=0.0, vram_mib=2048.0, owner_pid=owner_proc.pid)
                    idle_probe_dur = 40.0 if cycle == 3 else 120.0
                    dec = tracker.update(sim_t + idle_probe_dur, util_pct=0.0, vram_mib=2048.0, owner_pid=owner_proc.pid)
                    self.assertTrue(dec.should_lend, f"Expected should_lend on cycle {cycle}, dec={dec}")
                    if cycle == 3:
                        # Cycle-aware adaptation lowered threshold below base 60s after 2x 120s windows!
                        self.assertIsNotNone(dec.predicted_idle_s)
                        self.assertLess(dec.effective_threshold_s, 60.0)

                    with daemon._get_gpu_lock(0):
                        self.assertTrue(daemon._try_lend_owner_gpu_locked(0, daemon._owners[0]))
                    self.assertEqual(read_shm(owner_shm)["state"], REXP_STATE_LENT_OWNER)
                    time.sleep(0.15)

                    # Complete simulated 120s idle window cleanly on tracker before event-driven wake
                    tracker.update(sim_t + 120.0, util_pct=90.0, vram_mib=2048.0, owner_pid=owner_proc.pid)

                    # Event-driven Owner CUDA wakeup (ZERO proactive early return)
                    os.kill(owner_proc.pid, signal.SIGUSR1)
                    _wait_line(owner_proc, f"OWNER_CYCLE_DONE {cycle}")
                    self.assertEqual(read_shm(owner_shm)["state"], REXP_STATE_ACTIVE)
                    sim_t += 160.0

                done_line = _wait_line(owner_proc, "OWNER_ALL_DONE")
                self.assertIn("checksum=666", done_line)  # (100+21)+(200+22)+(300+23) = 666
                self.assertEqual(owner_proc.wait(timeout=5.0), 0)

                st_mid = daemon.get_status()
                bj = next(j for j in st_mid["borrowJobs"] if j["borrowId"] == bid)
                self.assertGreaterEqual(bj["freezeCount"], 3)
                reclaims = [e for e in st_mid["recentEvents"] if e["event"] == "RECLAIM"]
                self.assertEqual(len(reclaims), 3)
                self.assertTrue(all(e["trigger"] == "cuda_gate" for e in reclaims))

                # Release Owner -> Borrower finishes cleanly with exact checksum!
                daemon.release_owner(0, job_id="s1-owner")
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline:
                    daemon.poll_once()
                    bj_now = next(j for j in daemon.get_status()["borrowJobs"] if j["borrowId"] == bid)
                    if bj_now["state"] in (BorrowJobState.COMPLETED.value, BorrowJobState.FAILED.value):
                        break
                    time.sleep(0.1)
                self.assertEqual(bj_now["state"], BorrowJobState.COMPLETED.value)
                logs = daemon.get_borrow_logs(bid, lines=100)
                expected_borr = sum(s * 7 for s in range(1, 25))
                self.assertIn(f"BORR_DONE checksum={expected_borr}", logs["content"])
            finally:
                if owner_proc is not None and owner_proc.poll() is None:
                    owner_proc.kill()
                daemon.stop()

    def test_s2_noisy_dataloader_bursts_zero_false_lending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            env_objs = self._setup_daemon_env(tmp, min_idle_s=15.0, poll_interval_s=60.0)
            cfg: PreemptConfig = env_objs["cfg"]  # type: ignore[assignment]
            probe_json: Path = env_objs["probe_json"]  # type: ignore[assignment]
            daemon = PreemptDaemon(cfg)
            daemon.start()
            sleeper = subprocess.Popen(["sleep", "30"])
            try:
                daemon.register_owner(job_id="s2-owner", gpu_index=0, uid=os.getuid(), pid=sleeper.pid, gpu_count=1)
                daemon.submit_borrow({"name": "s2-waiter", "command": "echo should_not_lend", "gpuIndex": 0})
                for batch in range(10):
                    # 90% busy
                    probe_json.write_text(
                        json.dumps({"gpus": [{"index": 0, "util": 92, "memUsedMiB": 4096, "memTotalMiB": 32768}], "procs": []}),
                        encoding="utf-8",
                    )
                    daemon.poll_once()
                    # Short 0.1s idle gap (representing noisy burst well below min_idle_s=15s)
                    probe_json.write_text(
                        json.dumps({"gpus": [{"index": 0, "util": 0, "memUsedMiB": 4096, "memTotalMiB": 32768}], "procs": []}),
                        encoding="utf-8",
                    )
                    daemon.poll_once()
                    time.sleep(0.05)
                st = daemon.get_status()
                self.assertEqual(st["gpus"][0]["state"], GpuPreemptState.OWNER_ACTIVE.value)
                lends = [e for e in st["recentEvents"] if e["event"] == "LEND_OWNER_GPU"]
                self.assertEqual(len(lends), 0)
            finally:
                sleeper.kill()
                sleeper.wait(timeout=3.0)
                daemon.stop()

    def test_s3_fork_spawn_workers_and_async_memcpy_across_reclaim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            env_objs = self._setup_daemon_env(tmp, poll_interval_s=60.0)
            cfg: PreemptConfig = env_objs["cfg"]  # type: ignore[assignment]
            daemon = PreemptDaemon(cfg)
            daemon.start()
            owner_proc = None
            try:
                owner_shm = tmp / "run" / "shm" / "s3_owner.shm"
                create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
                owner_proc = subprocess.Popen(
                    [str(self.harness_bin), str(self.driver_so), "s3_fork_async"],
                    env={
                        **os.environ,
                        "LD_PRELOAD": str(self.gate_so),
                        "REXP_GATE_SHM": str(owner_shm),
                        "REXP_GATE_SOCK": str(cfg.gate_socket_path),
                    },
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                _wait_line(owner_proc, "S3_READY")
                daemon.register_owner(
                    job_id="s3-owner", gpu_index=0, uid=os.getuid(), pid=owner_proc.pid, shm_path=str(owner_shm)
                )
                sub = daemon.submit_borrow({"name": "s3-borr", "command": "sleep 30", "gpuIndex": 0})
                with daemon._get_gpu_lock(0):
                    self.assertTrue(daemon._try_lend_owner_gpu_locked(0, daemon._owners[0]))
                self.assertEqual(read_shm(owner_shm)["state"], REXP_STATE_LENT_OWNER)

                os.kill(owner_proc.pid, signal.SIGUSR1)
                ok_line = _wait_line(owner_proc, "S3_OK")
                self.assertIn("sum=2080", ok_line)  # sum(1..64) = 2080
                self.assertEqual(owner_proc.wait(timeout=5.0), 0)
                daemon.cancel_borrow(sub["borrowId"])
            finally:
                if owner_proc is not None and owner_proc.poll() is None:
                    owner_proc.kill()
                daemon.stop()

    def test_s4_multistream_8_threads_barrier_simultaneous_wakeup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            env_objs = self._setup_daemon_env(tmp, poll_interval_s=60.0)
            cfg: PreemptConfig = env_objs["cfg"]  # type: ignore[assignment]
            daemon = PreemptDaemon(cfg)
            daemon.start()
            owner_proc = None
            try:
                owner_shm = tmp / "run" / "shm" / "s4_owner.shm"
                create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
                owner_proc = subprocess.Popen(
                    [str(self.harness_bin), str(self.driver_so), "s4_barrier8"],
                    env={
                        **os.environ,
                        "LD_PRELOAD": str(self.gate_so),
                        "REXP_GATE_SHM": str(owner_shm),
                        "REXP_GATE_SOCK": str(cfg.gate_socket_path),
                    },
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                _wait_line(owner_proc, "S4_READY")
                daemon.register_owner(
                    job_id="s4-owner", gpu_index=0, uid=os.getuid(), pid=owner_proc.pid, shm_path=str(owner_shm)
                )
                sub = daemon.submit_borrow({"name": "s4-borr", "command": "sleep 30", "gpuIndex": 0})
                with daemon._get_gpu_lock(0):
                    self.assertTrue(daemon._try_lend_owner_gpu_locked(0, daemon._owners[0]))

                os.kill(owner_proc.pid, signal.SIGUSR1)
                _wait_line(owner_proc, "S4_OK", timeout_s=10.0)
                self.assertEqual(owner_proc.wait(timeout=5.0), 0)
                reclaims = [e for e in daemon.get_status()["recentEvents"] if e["event"] == "RECLAIM"]
                self.assertEqual(len(reclaims), 1)
                daemon.cancel_borrow(sub["borrowId"])
            finally:
                if owner_proc is not None and owner_proc.poll() is None:
                    owner_proc.kill()
                daemon.stop()

    def test_s5_state_a_zero_mib_cpu_owner_sudden_first_cuinit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            env_objs = self._setup_daemon_env(tmp, poll_interval_s=60.0)
            cfg: PreemptConfig = env_objs["cfg"]  # type: ignore[assignment]
            ckpt_log: Path = env_objs["ckpt_log"]  # type: ignore[assignment]
            nocuda_pids: Path = env_objs["nocuda_pids"]  # type: ignore[assignment]
            daemon = PreemptDaemon(cfg)
            daemon.start()
            owner_proc = None
            try:
                owner_shm = tmp / "run" / "shm" / "s5_owner.shm"
                create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
                owner_proc = subprocess.Popen(
                    [str(self.harness_bin), str(self.driver_so), "s5_cpu_first_cuinit"],
                    env={
                        **os.environ,
                        "LD_PRELOAD": str(self.gate_so),
                        "REXP_GATE_SHM": str(owner_shm),
                        "REXP_GATE_SOCK": str(cfg.gate_socket_path),
                    },
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                _wait_line(owner_proc, "S5_CPU_READY")
                # Mark owner PID as having 0 MiB / no CUDA context yet!
                nocuda_pids.write_text(json.dumps([owner_proc.pid]), encoding="utf-8")

                daemon.register_owner(
                    job_id="s5-cpu-owner", gpu_index=0, uid=os.getuid(), pid=owner_proc.pid, shm_path=str(owner_shm)
                )
                daemon._owners[0].vram_mib = 0
                sub = daemon.submit_borrow({"name": "s5-borr", "command": "sleep 30", "gpuIndex": 0})
                with daemon._get_gpu_lock(0):
                    self.assertTrue(daemon._try_lend_owner_gpu_locked(0, daemon._owners[0]))
                self.assertFalse(daemon._owners[0].checkpointed)
                time.sleep(0.1)
                g0_s5 = daemon.get_status()["gpus"][0]
                borr_pids = set(g0_s5.get("borrowerPids") or []) | ({int(g0_s5["borrowerPid"])} if g0_s5.get("borrowerPid") else set())

                # Owner suddenly calls cuInit(0) -> Borrower MUST be frozen before cuInit returns!
                os.kill(owner_proc.pid, signal.SIGUSR1)
                _wait_line(owner_proc, "S5_CUINIT_OK", timeout_s=10.0)
                self.assertEqual(owner_proc.wait(timeout=5.0), 0)

                actions = [json.loads(ln) for ln in ckpt_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                # Borrower was checkpointed; pure-CPU Owner was NEVER spuriously locked or restored!
                self.assertTrue(any(a["pid"] in borr_pids and a["action"] == "checkpoint" for a in actions))
                self.assertFalse(any(a["pid"] == owner_proc.pid and a["action"] in ("lock", "checkpoint", "restore") for a in actions))
                daemon.cancel_borrow(sub["borrowId"])
            finally:
                if owner_proc is not None and owner_proc.poll() is None:
                    owner_proc.kill()
                daemon.stop()

    def test_s6_slurm_prolog_epilog_and_drain_guard_coexistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            env_objs = self._setup_daemon_env(tmp, poll_interval_s=60.0)
            cfg: PreemptConfig = env_objs["cfg"]  # type: ignore[assignment]
            daemon = PreemptDaemon(cfg)
            daemon.start()

            bin_dir = tmp / "slurm_bin"
            _write_slurm_shims(bin_dir)
            state_file = tmp / "slurm.json"
            old_path = os.environ.get("PATH", "")
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{old_path}"
            os.environ["REXP_CX_SLURM_STATE"] = str(state_file)
            try:
                sub = daemon.submit_borrow({"name": "s6-borr", "command": "sleep 60", "gpuIndex": 0})
                bid = sub["borrowId"]
                borr_pid = sub["job"]["pid"]
                self.assertIsNotNone(borr_pid)

                # Run 3 SingleGpuDrainGuard ticks with active borrower PID exempted -> ZERO drain!
                sched = SlurmSchedulerPlugin(log_dir=str(tmp / "slurm_logs"))
                store = TelemetryStore(sqlite_path=":memory:")
                try:
                    store.upsert_node({"id": "cx-node-0", "provider": "static-ssh", "slurmNode": "cx-node-0", "os": "linux"})
                    guard = SingleGpuDrainGuard(sched)
                    base_ms = int(time.time() * 1000)
                    for tick in range(3):
                        now_ms = base_ms + tick * 1500
                        store.set_channel_status("cx-node-0", "gpu", {"state": "connected", "error": "", "at": now_ms})
                        store.update_gpus(
                            "cx-node-0",
                            [{"index": 0, "uuid": "GPU-CX-0", "name": "V100", "util": 85, "memUsedMiB": 8192, "memTotalMiB": 32768}],
                            now_ms=now_ms,
                        )
                        store.update_processes(
                            "cx-node-0",
                            [{"gpuUuid": "GPU-CX-0", "pid": borr_pid, "name": "sleep", "usedMemoryMiB": 8192, "user": "borrower"}],
                            now_ms=now_ms,
                        )
                        res = guard.reconcile_all(
                            store,
                            require_fresh=True,
                            now_ms=now_ms + 200,
                            exempt_pids_by_node={"cx-node-0": set(daemon.get_active_borrower_pids())},
                        )
                        self.assertEqual(res["results"][0]["actions"], [])
                finally:
                    store.close()

                # Real Slurm prolog.sh -> freezes borrower to 0 MiB synchronously & registers owner!
                rexp_wrap = _write_exec(
                    tmp / "rexp",
                    f"#!/usr/bin/env bash\nexec {shlex.quote(sys.executable)} -m rexp \"$@\"\n",
                )
                hook_env = {
                    **os.environ,
                    "REXP_BIN": str(rexp_wrap),
                    "REXP_PYTHON_BIN": sys.executable,
                    "REXP_PREEMPT_CONTROL_SOCK": str(cfg.control_socket_path),
                    "REXP_PREEMPT_RUNTIME_DIR": str(cfg.runtime_dir),
                    "REXP_GATE_LIB": str(self.gate_so),
                    "SLURM_JOB_ID": "9601",
                    "SLURM_JOB_GPUS": "0",
                    "SLURM_JOB_UID": str(os.getuid()),
                    "SLURM_NNODES": "1",
                }
                p_pro = subprocess.run(
                    ["bash", str(REPO_ROOT / "tools" / "slurm-preempt" / "prolog.sh")],
                    env=hook_env,
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    check=False,
                )
                self.assertEqual(p_pro.returncode, 0, p_pro.stderr)
                bj_frozen = next(j for j in daemon.get_status()["borrowJobs"] if j["borrowId"] == bid)
                self.assertEqual(bj_frozen["state"], BorrowJobState.FROZEN.value)

                # Real Slurm epilog.sh -> auto-resumes borrower!
                p_epi = subprocess.run(
                    ["bash", str(REPO_ROOT / "tools" / "slurm-preempt" / "epilog.sh")],
                    env=hook_env,
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    check=False,
                )
                self.assertEqual(p_epi.returncode, 0, p_epi.stderr)
                bj_resumed = next(j for j in daemon.get_status()["borrowJobs"] if j["borrowId"] == bid)
                self.assertEqual(bj_resumed["state"], BorrowJobState.RUNNING.value)
                self.assertTrue(bj_resumed["everRestored"])
                daemon.cancel_borrow(bid)
            finally:
                os.environ["PATH"] = old_path
                daemon.stop()

    def test_s7_large_vram_tight_memavailable_oom_fuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            # Tight MemAvailable: 18000 MiB (18432000 kB), reserve 8192 MiB, owner VRAM 12000 MiB -> needs 26192 MiB!
            env_objs = self._setup_daemon_env(tmp, mem_avail_kib=18432000, mem_reserve_mib=8192, poll_interval_s=60.0)
            cfg: PreemptConfig = env_objs["cfg"]  # type: ignore[assignment]
            meminfo: Path = env_objs["meminfo"]  # type: ignore[assignment]
            daemon = PreemptDaemon(cfg)
            daemon.start()
            sleeper = subprocess.Popen(["sleep", "30"], env={**os.environ, "LD_PRELOAD": str(self.gate_so)})
            try:
                daemon.register_owner(job_id="s7-owner", gpu_index=0, uid=os.getuid(), pid=sleeper.pid)
                daemon._owners[0].vram_mib = 12000
                sub = daemon.submit_borrow({"name": "s7-borr", "command": "sleep 30", "gpuIndex": 0})

                # Must REFUSE lending when host MemAvailable is too tight
                with daemon._get_gpu_lock(0):
                    lent_tight = daemon._try_lend_owner_gpu_locked(0, daemon._owners[0])
                self.assertFalse(lent_tight)
                self.assertEqual(daemon.get_status()["gpus"][0]["state"], GpuPreemptState.OWNER_ACTIVE.value)

                # Increase host MemAvailable to 40000 MiB -> lending now succeeds!
                meminfo.write_text("MemTotal: 131072000 kB\nMemAvailable: 40960000 kB\n", encoding="utf-8")
                with daemon._get_gpu_lock(0):
                    lent_ok = daemon._try_lend_owner_gpu_locked(0, daemon._owners[0])
                self.assertTrue(lent_ok)
                self.assertEqual(daemon.get_status()["gpus"][0]["state"], GpuPreemptState.BORROWED_FROM_OWNER.value)
                daemon.cancel_borrow(sub["borrowId"])
            finally:
                sleeper.kill()
                sleeper.wait(timeout=3.0)
                daemon.stop()

    def test_s8_runtime_unsupported_apis_and_external_nongate_process_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            env_objs = self._setup_daemon_env(tmp, gpus=[0, 1], poll_interval_s=60.0)
            cfg: PreemptConfig = env_objs["cfg"]  # type: ignore[assignment]
            ckpt_log: Path = env_objs["ckpt_log"]  # type: ignore[assignment]
            probe_json: Path = env_objs["probe_json"]  # type: ignore[assignment]
            daemon = PreemptDaemon(cfg)
            daemon.start()
            owner_proc = None
            ext_proc = subprocess.Popen(["sleep", "30"])
            try:
                # Part A: Resolve cuMemAllocManaged/cuIpcGetMemHandle/ncclCommInitRank -> stays ELIGIBLE!
                owner_shm = tmp / "run" / "shm" / "s8_owner.shm"
                create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
                owner_proc = subprocess.Popen(
                    [str(self.harness_bin), str(self.driver_so), "s8_resolve_then_ipc"],
                    env={
                        **os.environ,
                        "LD_PRELOAD": str(self.gate_so),
                        "REXP_GATE_SHM": str(owner_shm),
                        "REXP_GATE_SOCK": str(cfg.gate_socket_path),
                    },
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                _wait_line(owner_proc, "S8_RESOLVED")
                daemon.register_owner(
                    job_id="s8-owner", gpu_index=0, uid=os.getuid(), pid=owner_proc.pid, shm_path=str(owner_shm)
                )
                time.sleep(0.1)
                self.assertTrue(daemon._owners[0].is_lending_eligible()[0])

                # Now ACTUALLY call cuIpcGetMemHandle -> disqualifies State B!
                os.kill(owner_proc.pid, signal.SIGUSR1)
                _wait_line(owner_proc, "S8_IPC_CALLED")
                self.assertEqual(owner_proc.wait(timeout=5.0), 0)
                ok_after, reason_after = daemon._owners[0].is_lending_eligible()
                self.assertFalse(ok_after)
                self.assertIn("unsupported_api:ipc", reason_after or "")

                # Part B: External non-gate process on GPU 1 -> DISABLED & NEVER touched!
                probe_json.write_text(
                    json.dumps(
                        {
                            "gpus": [
                                {"index": 0, "util": 0, "memUsedMiB": 0, "memTotalMiB": 32768, "uuid": "GPU-CX-0"},
                                {"index": 1, "util": 65, "memUsedMiB": 14000, "memTotalMiB": 32768, "uuid": "GPU-CX-1"},
                            ],
                            "procs": [{"uuid": "GPU-CX-1", "pid": ext_proc.pid, "usedMemoryMiB": 14000, "name": "vllm"}],
                        }
                    ),
                    encoding="utf-8",
                )
                # 2-tick external confirmation counter before transitioning IDLE_FREE -> DISABLED
                daemon.poll_once()
                daemon.poll_once()
                st = daemon.get_status()
                g1 = next(g for g in st["gpus"] if g["index"] == 1)
                self.assertEqual(g1["state"], GpuPreemptState.DISABLED.value)
                self.assertIn(f"external_process:pid={ext_proc.pid}", g1["disabledReason"] or "")
                # External process must still be alive & untouched by cuda-checkpoint
                self.assertIsNone(ext_proc.poll())
                actions = [json.loads(ln) for ln in ckpt_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertFalse(any(a["pid"] == ext_proc.pid for a in actions))

                # Once external process exits, GPU 1 recovers cleanly back to IDLE_FREE
                probe_json.write_text(
                    json.dumps(
                        {
                            "gpus": [
                                {"index": 0, "util": 0, "memUsedMiB": 0, "memTotalMiB": 32768, "uuid": "GPU-CX-0"},
                                {"index": 1, "util": 0, "memUsedMiB": 0, "memTotalMiB": 32768, "uuid": "GPU-CX-1"},
                            ],
                            "procs": [],
                        }
                    ),
                    encoding="utf-8",
                )
                daemon.poll_once()
                g1_after = next(g for g in daemon.get_status()["gpus"] if g["index"] == 1)
                self.assertEqual(g1_after["state"], GpuPreemptState.IDLE_FREE.value)
            finally:
                if owner_proc is not None and owner_proc.poll() is None:
                    owner_proc.kill()
                ext_proc.kill()
                ext_proc.wait(timeout=3.0)
                daemon.stop()

    def test_s9_fault_injection_trio_lock_timeout_cancel_53_and_sigkill_recovery(self) -> None:
        # (9a) Uncooperative Borrower lock timeout -> fallback eviction unblocks Owner!
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            env_objs = self._setup_daemon_env(tmp, poll_interval_s=60.0)
            cfg: PreemptConfig = env_objs["cfg"]  # type: ignore[assignment]
            fail_lock: Path = env_objs["fail_lock"]  # type: ignore[assignment]
            daemon = PreemptDaemon(cfg)
            daemon.start()
            owner_proc = None
            try:
                owner_shm = tmp / "run" / "shm" / "s9a_owner.shm"
                create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
                owner_proc = subprocess.Popen(
                    [str(self.harness_bin), str(self.driver_so), "s1_owner", "1"],
                    env={
                        **os.environ,
                        "LD_PRELOAD": str(self.gate_so),
                        "REXP_GATE_SHM": str(owner_shm),
                        "REXP_GATE_SOCK": str(cfg.gate_socket_path),
                    },
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                _wait_line(owner_proc, "OWNER_IDLE 1")
                daemon.register_owner(
                    job_id="s9a-owner", gpu_index=0, uid=os.getuid(), pid=owner_proc.pid, shm_path=str(owner_shm)
                )
                sub = daemon.submit_borrow({"name": "s9a-uncoop", "command": "sleep 60", "gpuIndex": 0, "autoRequeue": True})
                bid = sub["borrowId"]
                with daemon._get_gpu_lock(0):
                    self.assertTrue(daemon._try_lend_owner_gpu_locked(0, daemon._owners[0]))
                time.sleep(0.1)
                g0_st = daemon.get_status()["gpus"][0]
                borr_pids = list(set(g0_st.get("borrowerPids") or []) | ({int(g0_st["borrowerPid"])} if g0_st.get("borrowerPid") else set()))
                # Inject lock timeout error for every PID in this borrower tree!
                fail_lock.write_text(json.dumps(borr_pids), encoding="utf-8")

                # Owner calls CUDA -> daemon tries lock, gets timeout, immediately evicts & requeues Borrower, unblocks Owner!
                os.kill(owner_proc.pid, signal.SIGUSR1)
                _wait_line(owner_proc, "OWNER_ALL_DONE", timeout_s=10.0)
                self.assertEqual(owner_proc.wait(timeout=5.0), 0)

                st = daemon.get_status()
                bj = next(j for j in st["borrowJobs"] if j["borrowId"] == bid)
                self.assertEqual(bj["state"], BorrowJobState.QUEUED.value)
                self.assertTrue(any(e["event"] == "EVICT_BORROWER" for e in st["recentEvents"]))
                daemon.cancel_borrow(bid)
            finally:
                if owner_proc is not None and owner_proc.poll() is None:
                    owner_proc.kill()
                daemon.stop()

        # (9b) #53 suspend-before-kill across RUNNING, FROZEN, and ever_restored=True
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            env_objs = self._setup_daemon_env(tmp, poll_interval_s=60.0)
            cfg = env_objs["cfg"]  # type: ignore[assignment]
            ckpt_log: Path = env_objs["ckpt_log"]  # type: ignore[assignment]
            daemon = PreemptDaemon(cfg)
            daemon.start()
            try:
                # 1. RUNNING cancel -> lock + checkpoint before SIGKILL
                s_run = daemon.submit_borrow({"name": "c-run", "command": "sleep 60", "gpuIndex": 0})
                time.sleep(0.1)
                p_run_set = set(daemon.get_status()["gpus"][0]["borrowerPids"]) | {int(s_run["job"]["pid"])}
                r_run = daemon.cancel_borrow(s_run["borrowId"])
                self.assertTrue(r_run["suspendBeforeKill"])

                # 2. FROZEN cancel -> already checkpointed; cancel succeeds cleanly without second lock
                s_frz = daemon.submit_borrow({"name": "c-frz", "command": "sleep 60", "gpuIndex": 0})
                time.sleep(0.1)
                p_frz_set = set(daemon.get_status()["gpus"][0]["borrowerPids"]) | {int(s_frz["job"]["pid"])}
                daemon.reclaim_gpu(0, reason="freeze_for_test")
                r_frz = daemon.cancel_borrow(s_frz["borrowId"])
                self.assertTrue(r_frz["suspendBeforeKill"])

                # 3. ever_restored=True cancel -> freeze -> resume -> cancel MUST suspend-before-kill again!
                s_res = daemon.submit_borrow({"name": "c-res", "command": "sleep 60", "gpuIndex": 0})
                time.sleep(0.1)
                p_res_set = set(daemon.get_status()["gpus"][0]["borrowerPids"]) | {int(s_res["job"]["pid"])}
                daemon.reclaim_gpu(0, reason="freeze_before_resume")
                daemon.release_owner(0)  # dispatches & resumes frozen borrower -> ever_restored=True!
                bj_res = next(j for j in daemon.get_status()["borrowJobs"] if j["borrowId"] == s_res["borrowId"])
                self.assertTrue(bj_res["everRestored"])
                r_res = daemon.cancel_borrow(s_res["borrowId"])
                self.assertTrue(r_res["suspendBeforeKill"])

                actions = [json.loads(ln) for ln in ckpt_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                run_acts = [a["action"] for a in actions if a["pid"] in p_run_set]
                frz_acts = [a["action"] for a in actions if a["pid"] in p_frz_set]
                res_acts = [a["action"] for a in actions if a["pid"] in p_res_set]
                self.assertEqual(run_acts, ["lock", "checkpoint"])
                self.assertEqual(frz_acts, ["lock", "checkpoint"])
                # For restored borrower: freeze(lock,ckpt) -> resume(restore,unlock) -> cancel(lock,ckpt)!
                self.assertEqual(res_acts, ["lock", "checkpoint", "restore", "unlock", "lock", "checkpoint"])
            finally:
                daemon.stop()

        # (9c) SIGKILL daemon mid-borrow with live Borrower + lent Owner -> restart recovers & unblocks Owner!
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            env_objs = self._setup_daemon_env(tmp, poll_interval_s=60.0)
            cfg = env_objs["cfg"]  # type: ignore[assignment]
            cfg_yaml = tmp / "s9c.yaml"
            cfg_yaml.write_text(
                "\n".join(
                    [
                        f"node_id: {cfg.node_id}",
                        f"slurm_node: {cfg.slurm_node}",
                        "enabled_gpus: [0]",
                        f"cuda_checkpoint_bin: {cfg.cuda_checkpoint_bin}",
                        f"gate_lib_path: {cfg.gate_lib_path}",
                        f"gpu_probe_bin: {cfg.gpu_probe_bin}",
                        f"runtime_dir: {cfg.runtime_dir}",
                        f"state_db_path: {cfg.state_db_path}",
                        f"borrow_log_dir: {cfg.borrow_log_dir}",
                        f"meminfo_path: {cfg.meminfo_path}",
                        "use_systemd_scope: false",
                    ]
                ),
                encoding="utf-8",
            )
            d1 = subprocess.Popen(
                [sys.executable, "-m", "rexp", "preempt", "daemon", "--config", str(cfg_yaml)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            d2 = None
            owner_proc = None
            try:
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and not cfg.control_socket_path.exists():
                    time.sleep(0.05)
                self.assertTrue(cfg.control_socket_path.exists())

                owner_shm = tmp / "run" / "shm" / "s9c_owner.shm"
                create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
                owner_proc = subprocess.Popen(
                    [str(self.harness_bin), str(self.driver_so), "s1_owner", "1"],
                    env={
                        **os.environ,
                        "LD_PRELOAD": str(self.gate_so),
                        "REXP_GATE_SHM": str(owner_shm),
                        "REXP_GATE_SOCK": str(cfg.gate_socket_path),
                        "REXP_GATE_TIMEOUT_MS": "15000",
                    },
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                _wait_line(owner_proc, "OWNER_IDLE 1")
                control_request(
                    cfg.control_socket_path,
                    {
                        "action": "REGISTER_OWNER",
                        "job_id": "s9c-owner",
                        "gpu_index": 0,
                        "uid": os.getuid(),
                        "pid": owner_proc.pid,
                        "shm_path": str(owner_shm),
                    },
                )
                write_shm_state(owner_shm, REXP_STATE_LENT_OWNER)
                os.kill(d1.pid, signal.SIGKILL)
                d1.wait(timeout=5.0)

                os.kill(owner_proc.pid, signal.SIGUSR1)
                time.sleep(0.2)
                self.assertIsNone(owner_proc.poll())

                d2 = subprocess.Popen(
                    [sys.executable, "-m", "rexp", "preempt", "daemon", "--config", str(cfg_yaml)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                _wait_line(owner_proc, "OWNER_ALL_DONE", timeout_s=10.0)
                self.assertEqual(owner_proc.wait(timeout=5.0), 0)
                self.assertEqual(read_shm(owner_shm)["state"], REXP_STATE_ACTIVE)
            finally:
                for p in (owner_proc, d1, d2):
                    if p is not None and p.poll() is None:
                        p.kill()
                        p.wait(timeout=3.0)

    def test_s10_four_gpus_parallel_borrowing_and_hub_http_mcp_fairness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            env_objs = self._setup_daemon_env(tmp, gpus=[0, 1, 2, 3], poll_interval_s=0.15)
            cfg: PreemptConfig = env_objs["cfg"]  # type: ignore[assignment]
            daemon = PreemptDaemon(cfg)
            daemon.start()

            hub_cfg = {
                "plugins": {
                    "providers": {
                        "static-ssh": {
                            "enabled": True,
                            "hosts": [
                                {
                                    "id": "cx-node-0",
                                    "name": "CX 4-GPU Node",
                                    "local": True,
                                    "slurmNode": "cx-node-0",
                                    "os": "linux",
                                    "preemption": {
                                        "enabled": True,
                                        "local": True,
                                        "controlSocket": str(cfg.control_socket_path),
                                    },
                                }
                            ],
                        },
                        "slurm-nodes": {"enabled": False},
                    }
                }
            }
            srv = make_hub_server(str(tmp / "hub"), "127.0.0.1", 0, kernel_config=hub_cfg, sqlite_path=":memory:")
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                # Init MCP session
                st, hdrs, _ = _http_json(
                    port,
                    "POST",
                    "/mcp",
                    body={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "s10", "version": "1"}},
                    },
                )
                self.assertEqual(st, 200)
                m_hdrs = {"Mcp-Session-Id": hdrs["mcp-session-id"], "MCP-Protocol-Version": "2025-03-26"}

                # Submit 6 real jobs across 4 GPUs (first 4 start immediately, 2 queue and run fairly as slots free!)
                job_ids: list[str] = []
                for idx in range(6):
                    cmd = f"echo S10_JOB_{idx}; sleep 0.25; echo S10_DONE_{idx}"
                    if idx < 3:
                        s, _, b = _http_json(
                            port,
                            "POST",
                            "/api/preemption/borrow",
                            body={"name": f"s10-j{idx}", "command": cmd, "node": "cx-node-0", "autoRequeue": True},
                        )
                        self.assertEqual(s, 200)
                        job_ids.append(b["data"]["borrowId"])
                    else:
                        s, _, b = _http_json(
                            port,
                            "POST",
                            "/mcp",
                            body={
                                "jsonrpc": "2.0",
                                "id": 10 + idx,
                                "method": "tools/call",
                                "params": {
                                    "name": "preemption_submit_borrow",
                                    "arguments": {"name": f"s10-j{idx}", "command": cmd, "node": "cx-node-0", "auto_requeue": True},
                                },
                            },
                            headers=m_hdrs,
                        )
                        self.assertEqual(s, 200)
                        self.assertFalse(b["result"]["isError"])
                        job_ids.append(json.loads(b["result"]["content"][0]["text"])["data"]["borrowId"])

                # Wait for all 6 jobs to complete across the 4 GPUs (fair draining, zero starvation)
                deadline = time.monotonic() + 15.0
                completed_count = 0
                while time.monotonic() < deadline:
                    s, _, st_body = _http_json(port, "GET", "/api/preemption/status")
                    self.assertEqual(s, 200)
                    jobs = {j["borrowId"]: j for j in st_body["data"]["borrowJobs"]}
                    completed_count = sum(1 for jid in job_ids if jobs.get(jid, {}).get("state") == "COMPLETED")
                    if completed_count == 6:
                        break
                    time.sleep(0.15)
                self.assertEqual(completed_count, 6)

                # Every single job produced its real log output and left zero leaked active PIDs
                for idx, jid in enumerate(job_ids):
                    ls, _, lb = _http_json(port, "GET", f"/api/preemption/borrow/{jid}/logs?lines=20")
                    self.assertEqual(ls, 200)
                    self.assertIn(f"S10_DONE_{idx}", lb["data"]["content"])
                self.assertEqual(daemon.get_active_borrower_pids(), [])
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=3.0)
                daemon.stop()


if __name__ == "__main__":
    unittest.main()
