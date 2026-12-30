"""Real OS/C/ELF/SO_PEERCRED integration tests for `librexp_gpu_gate.so`, `rexp-preemptd`, and Slurm hooks.

Runs on Linux (`ubuntu-24.04` in GitHub Actions CI) with ZERO `unittest.mock` standing in for SUT:
- Compiles real `librexp_gpu_gate.so` with `gcc -shared -fPIC -O2 -Wall -Wextra -Werror`
- Compiles real `libtest_cuda_driver.so` + real C test binaries exercising:
    * x86_64 `.text` trampoline register & stack fidelity (10,000 calls: 6 int regs + 2 stack ints + 4 XMM doubles)
    * Distinct `flags=0` vs `flags=2` pointer deduplication via recursive `cuGetProcAddress_v2`
    * Event-driven reclaim over real Unix `gate.sock` verified via Linux kernel `SO_PEERCRED`
    * Passive `state=2` (`FROZEN_BORROWER`) zero-socket-spam wait across `SIGCONT` -> restore -> `state=0`
    * 8-thread concurrent gate contention & `fork()` (`pthread_atfork`) safety
    * Runtime `UNSUPPORTED` API reporting ONLY on invocation (zero false positives at resolve time)
    * `SO_PEERCRED` spoofing rejection
    * NVIDIA `#53` suspend-before-kill audit ordering
    * Daemon `SIGKILL` crash recovery unblocking a lent Owner
    * Real `bash` execution of `task_prolog.sh`, `prolog.sh`, and `epilog.sh`
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.schedulers.drain_guard import SingleGpuDrainGuard
from rexp.hub.plugins.schedulers.slurm import SlurmSchedulerPlugin
from rexp.preempt.daemon import PreemptDaemon, control_request
from rexp.preempt.gate_build import compile_gate_library
from rexp.preempt.models import BorrowJobState, GpuPreemptState, PreemptConfig
from rexp.preempt.shm import (
    REXP_STATE_ACTIVE,
    REXP_STATE_FROZEN_BORROWER,
    REXP_STATE_LENT_OWNER,
    create_shm_file,
    read_shm,
    write_shm_state,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

_TEST_CUDA_DRIVER_C = r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>

static atomic_int g_ctx_get_dev_calls = 0;
static atomic_int g_managed_calls = 0;

int cuCtxGetDevice(int *device) {
    atomic_fetch_add(&g_ctx_get_dev_calls, 1);
    if (device) *device = 0;
    return 0;
}

int cuCtxSynchronize(void) {
    return 0;
}

int cuStreamQuery_legacy(void *s) {
    (void)s;
    return 101;
}

int cuStreamQuery_ptds(void *s) {
    (void)s;
    return 202;
}

double cuTestAbiFidelity(
    int64_t a1, int64_t a2, int64_t a3, int64_t a4, int64_t a5, int64_t a6,
    int64_t a7, int64_t a8,
    double d1, double d2, double d3, double d4) {
    double sum_i = (double)(a1 + a2 * 2 + a3 * 3 + a4 * 4 + a5 * 5 + a6 * 6 + a7 * 7 + a8 * 8);
    return sum_i + d1 * 0.5 + d2 * 0.25 + d3 * 0.125 + d4 * 0.0625;
}

int cuMemAllocManaged(uint64_t *dptr, size_t bytesize, unsigned int flags) {
    (void)bytesize;
    (void)flags;
    atomic_fetch_add(&g_managed_calls, 1);
    if (dptr) *dptr = 0xdeadbeefULL;
    return 0;
}

int cuIpcGetMemHandle(void *pHandle, uint64_t dptr) {
    (void)dptr;
    if (pHandle) memset(pHandle, 0x42, 64);
    return 0;
}

int cuCtxEnablePeerAccess(void *peerContext, unsigned int flags) {
    (void)peerContext;
    (void)flags;
    return 0;
}

int ncclCommInitAll(void **comm, int ndev, const int *devlist) {
    (void)comm;
    (void)ndev;
    (void)devlist;
    return 0;
}

int cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *symbolStatus);

int cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags) {
    return cuGetProcAddress_v2(symbol, pfn, cudaVersion, flags, NULL);
}

int cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *symbolStatus) {
    if (!symbol || !pfn) return 1;
    if (symbolStatus) *symbolStatus = 0;
    if (strcmp(symbol, "cuGetProcAddress") == 0) {
        *pfn = (cudaVersion >= 12000) ? (void *)cuGetProcAddress_v2 : (void *)cuGetProcAddress;
        return 0;
    }
    if (strcmp(symbol, "cuGetProcAddress_v2") == 0) {
        *pfn = (void *)cuGetProcAddress_v2;
        return 0;
    }
    if (strcmp(symbol, "cuCtxGetDevice") == 0) {
        *pfn = (void *)cuCtxGetDevice;
        return 0;
    }
    if (strcmp(symbol, "cuCtxSynchronize") == 0) {
        *pfn = (void *)cuCtxSynchronize;
        return 0;
    }
    if (strcmp(symbol, "cuStreamQuery") == 0) {
        *pfn = (flags == 2) ? (void *)cuStreamQuery_ptds : (void *)cuStreamQuery_legacy;
        return 0;
    }
    if (strcmp(symbol, "cuTestAbiFidelity") == 0) {
        *pfn = (void *)cuTestAbiFidelity;
        return 0;
    }
    if (strcmp(symbol, "cuMemAllocManaged") == 0) {
        *pfn = (void *)cuMemAllocManaged;
        return 0;
    }
    if (strcmp(symbol, "cuIpcGetMemHandle") == 0) {
        *pfn = (void *)cuIpcGetMemHandle;
        return 0;
    }
    if (strcmp(symbol, "cuCtxEnablePeerAccess") == 0) {
        *pfn = (void *)cuCtxEnablePeerAccess;
        return 0;
    }
    return 500;
}
"""

_TEST_HARNESS_C = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

typedef int (*gpa_v2_fn)(const char *, void **, int, uint64_t, int *);
typedef int (*ctx_get_dev_fn)(int *);
typedef int (*stream_query_fn)(void *);
typedef double (*abi_fn)(
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
    double, double, double, double);
typedef int (*alloc_managed_fn)(uint64_t *, size_t, unsigned int);

static volatile sig_atomic_t g_go = 0;
static void on_usr1(int sig) { (void)sig; g_go = 1; }

typedef struct {
    abi_fn fn;
    int tid;
    int ok;
} ThreadArg;

static void *thread_worker(void *arg) {
    ThreadArg *ta = (ThreadArg *)arg;
    double got = ta->fn(1 + ta->tid, 2, 3, 4, 5, 6, 7, 8, 1.5, 2.5, 3.5, 4.5);
    double expected = (double)((1 + ta->tid) + 2*2 + 3*3 + 4*4 + 5*5 + 6*6 + 7*7 + 8*8)
        + 1.5*0.5 + 2.5*0.25 + 3.5*0.125 + 4.5*0.0625;
    ta->ok = (fabs(got - expected) < 1e-9);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <driver.so> <mode>\n", argv[0]);
        return 2;
    }
    const char *driver_path = argv[1];
    const char *mode = argv[2];

    void *lib = dlopen(driver_path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 3;
    }

    gpa_v2_fn gpa_v2 = (gpa_v2_fn)dlsym(lib, "cuGetProcAddress_v2");
    if (!gpa_v2) {
        fprintf(stderr, "dlsym cuGetProcAddress_v2 failed\n");
        return 4;
    }
    /* PyTorch CUDA 12 pattern: resolve cuGetProcAddress(ver=12000) recursively! */
    void *gpa_inner_ptr = NULL;
    int status = -1;
    if (gpa_v2("cuGetProcAddress", &gpa_inner_ptr, 12000, 0, &status) != 0 || !gpa_inner_ptr) {
        fprintf(stderr, "recursive cuGetProcAddress failed\n");
        return 5;
    }
    gpa_v2_fn gpa = (gpa_v2_fn)gpa_inner_ptr;

    void *p_abi = NULL, *p_dev = NULL, *p_sq0 = NULL, *p_sq2 = NULL, *p_uvm = NULL;
    if (gpa("cuTestAbiFidelity", &p_abi, 12000, 0, &status) != 0) return 6;
    if (gpa("cuCtxGetDevice", &p_dev, 12000, 0, &status) != 0) return 7;
    if (gpa("cuStreamQuery", &p_sq0, 12000, 0, &status) != 0) return 8;
    if (gpa("cuStreamQuery", &p_sq2, 12000, 2, &status) != 0) return 9;
    if (gpa("cuMemAllocManaged", &p_uvm, 12000, 0, &status) != 0) return 10;

    abi_fn fn_abi = (abi_fn)p_abi;
    ctx_get_dev_fn fn_dev = (ctx_get_dev_fn)p_dev;
    stream_query_fn fn_sq0 = (stream_query_fn)p_sq0;
    stream_query_fn fn_sq2 = (stream_query_fn)p_sq2;
    alloc_managed_fn fn_uvm = (alloc_managed_fn)p_uvm;

    if (strcmp(mode, "abi") == 0) {
        if (fn_sq0(NULL) != 101 || fn_sq2(NULL) != 202) {
            fprintf(stderr, "flags=0 vs flags=2 clobbered: %d vs %d\n", fn_sq0(NULL), fn_sq2(NULL));
            return 11;
        }
        for (int i = 0; i < 10000; ++i) {
            int64_t a1 = i + 1, a2 = i + 2, a3 = i + 3, a4 = i + 4;
            int64_t a5 = i + 5, a6 = i + 6, a7 = i + 7, a8 = i + 8;
            double d1 = (double)i + 0.125, d2 = (double)i + 0.25, d3 = (double)i + 0.5, d4 = (double)i + 0.75;
            double got = fn_abi(a1, a2, a3, a4, a5, a6, a7, a8, d1, d2, d3, d4);
            double exp = (double)(a1 + a2*2 + a3*3 + a4*4 + a5*5 + a6*6 + a7*7 + a8*8)
                + d1*0.5 + d2*0.25 + d3*0.125 + d4*0.0625;
            if (fabs(got - exp) > 1e-9) {
                fprintf(stderr, "ABI mismatch at iter %d: got=%f exp=%f\n", i, got, exp);
                return 12;
            }
        }
        printf("ABI_OK\n");
        fflush(stdout);
        return 0;
    }

    if (strcmp(mode, "owner_wait_usr1") == 0) {
        signal(SIGUSR1, on_usr1);
        printf("READY pid=%d\n", (int)getpid());
        fflush(stdout);
        while (!g_go) {
            usleep(10000);
        }
        int dev = -1;
        int rc = fn_dev(&dev);
        double abi_val = fn_abi(10, 20, 30, 40, 50, 60, 70, 80, 1.0, 2.0, 3.0, 4.0);
        double abi_exp = (double)(10 + 40 + 90 + 160 + 250 + 360 + 490 + 640) + 0.5 + 0.5 + 0.375 + 0.25;
        if (rc != 0 || dev != 0 || fabs(abi_val - abi_exp) > 1e-9) {
            fprintf(stderr, "owner call mismatch rc=%d dev=%d abi=%f\n", rc, dev, abi_val);
            return 13;
        }
        printf("OWNER_UNBLOCKED rc=%d dev=%d\n", rc, dev);
        fflush(stdout);
        return 0;
    }

    if (strcmp(mode, "borrower_loop") == 0) {
        int steps = (argc >= 4) ? atoi(argv[3]) : 6;
        printf("BORR_START pid=%d\n", (int)getpid());
        fflush(stdout);
        for (int i = 0; i < steps; ++i) {
            int dev = -1;
            int rc = fn_dev(&dev);
            if (rc != 0 || dev != 0) return 14;
            printf("BORR_STEP %d\n", i);
            fflush(stdout);
            usleep(80000);
        }
        printf("BORR_DONE\n");
        fflush(stdout);
        return 0;
    }

    if (strcmp(mode, "threads_and_fork") == 0) {
        signal(SIGUSR1, on_usr1);
        printf("READY pid=%d\n", (int)getpid());
        fflush(stdout);
        while (!g_go) usleep(10000);

        pthread_t th[8];
        ThreadArg args[8];
        for (int i = 0; i < 8; ++i) {
            args[i].fn = fn_abi;
            args[i].tid = i;
            args[i].ok = 0;
            pthread_create(&th[i], NULL, thread_worker, &args[i]);
        }
        for (int i = 0; i < 8; ++i) {
            pthread_join(th[i], NULL);
            if (!args[i].ok) {
                fprintf(stderr, "thread %d ABI mismatch\n", i);
                return 15;
            }
        }
        /* Fork safety check (pthread_atfork) */
        pid_t child = fork();
        if (child == 0) {
            int dev = -1;
            int rc = fn_dev(&dev);
            _exit((rc == 0 && dev == 0) ? 0 : 20);
        }
        int wstatus = 0;
        waitpid(child, &wstatus, 0);
        if (!WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0) {
            fprintf(stderr, "fork child failed status=%d\n", wstatus);
            return 16;
        }
        printf("THREADS_FORK_OK\n");
        fflush(stdout);
        return 0;
    }

    if (strcmp(mode, "unsup_resolve_then_call") == 0) {
        /* Resolve already happened above (cuMemAllocManaged) — MUST NOT have reported yet! */
        signal(SIGUSR1, on_usr1);
        printf("RESOLVED pid=%d\n", (int)getpid());
        fflush(stdout);
        while (!g_go) usleep(10000);
        uint64_t dptr = 0;
        int rc = fn_uvm(&dptr, 4096, 1);
        if (rc != 0 || dptr != 0xdeadbeefULL) {
            fprintf(stderr, "uvm call failed rc=%d dptr=%llu\n", rc, (unsigned long long)dptr);
            return 17;
        }
        printf("UVM_CALLED\n");
        fflush(stdout);
        return 0;
    }

    fprintf(stderr, "unknown mode %s\n", mode);
    return 99;
}
"""

_FAKE_CUDA_CHECKPOINT_PY = r"""#!/usr/bin/env python3
import json, os, pathlib, sys, time

LOG_PATH = pathlib.Path(os.environ["REXP_TEST_CKPT_LOG"])
STATE_PATH = pathlib.Path(os.environ["REXP_TEST_CKPT_STATE"])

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

with open(LOG_PATH, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"ts": time.time(), "action": action, "pid": int(pid)}) + "\n")

if action == "get-state":
    print(state.get(pid, "running"))
    sys.exit(0)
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

_FAKE_GPU_PROBE_PY = r"""#!/usr/bin/env python3
import json, os, pathlib, sys

PROBE_FILE = pathlib.Path(os.environ["REXP_TEST_GPU_PROBE_JSON"])
data = json.loads(PROBE_FILE.read_text(encoding="utf-8")) if PROBE_FILE.is_file() else {"gpus": [], "procs": []}
joined = " ".join(sys.argv[1:])
if "--query-gpu" in joined:
    for g in data.get("gpus", []):
        uid = g.get("uuid") or f"GPU-{g['index']}"
        print(f"{g['index']}, {g['util']}, {g['memUsedMiB']}, {g['memTotalMiB']}, {uid}")
elif "--query-compute-apps" in joined:
    for p in data.get("procs", []):
        print(f"{p.get('uuid', 'GPU-0')}, {p['pid']}, {p['usedMemoryMiB']}, {p.get('name', 'python')}")
"""


def _write_exec(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def _wait_line(proc: subprocess.Popen[str], prefix: str, timeout_s: float = 10.0) -> str:
    deadline = time.monotonic() + timeout_s
    lines: list[str] = []
    assert proc.stdout is not None
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if line:
            clean = line.strip()
            lines.append(clean)
            if clean.startswith(prefix):
                return clean
        elif proc.poll() is not None:
            break
        else:
            time.sleep(0.02)
    raise AssertionError(f"Did not observe line starting with {prefix!r}; seen={lines!r} rc={proc.poll()}")


@unittest.skipUnless(sys.platform == "linux" and shutil.which("gcc"), "Linux + gcc required for real C LD_PRELOAD tests")
class TestPreemptGateAndDaemonIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._build_dir_obj = tempfile.TemporaryDirectory(prefix="rexp-preempt-c-")
        cls.build_dir = Path(cls._build_dir_obj.name)

        # 1. Compile REAL librexp_gpu_gate.so with -Wall -Wextra -Werror
        cls.gate_so = compile_gate_library(cls.build_dir / "librexp_gpu_gate.so")

        # 2. Compile REAL libtest_cuda_driver.so
        drv_c = cls.build_dir / "test_cuda_driver.c"
        drv_c.write_text(_TEST_CUDA_DRIVER_C, encoding="utf-8")
        cls.driver_so = cls.build_dir / "libtest_cuda_driver.so"
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror", str(drv_c), "-o", str(cls.driver_so)],
            check=True,
        )

        # 3. Compile REAL C harness executable
        harness_c = cls.build_dir / "test_gate_harness.c"
        harness_c.write_text(_TEST_HARNESS_C, encoding="utf-8")
        cls.harness_bin = cls.build_dir / "test_gate_harness"
        subprocess.run(
            [
                "gcc",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                str(harness_c),
                "-o",
                str(cls.harness_bin),
                "-ldl",
                "-lpthread",
                "-lm",
            ],
            check=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._build_dir_obj.cleanup()

    def setUp(self) -> None:
        self._saved_environ = os.environ.copy()

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._saved_environ)

    def _make_daemon_env(
        self,
        tmp: Path,
        *,
        gpus: list[int] | None = None,
        min_idle_s: float = 1.0,
        poll_interval_s: float = 0.2,
    ) -> tuple[PreemptConfig, Path, Path, Path]:
        tmp.mkdir(parents=True, exist_ok=True)
        gpu_list = gpus if gpus is not None else [0]
        ckpt_log = tmp / "ckpt.jsonl"
        ckpt_state = tmp / "ckpt_state.json"
        probe_json = tmp / "gpu_probe.json"
        probe_json.write_text(
            json.dumps(
                {
                    "gpus": [
                        {"index": g, "util": 0, "memUsedMiB": 2048, "memTotalMiB": 32768, "uuid": f"GPU-{g}"}
                        for g in gpu_list
                    ],
                    "procs": [],
                }
            ),
            encoding="utf-8",
        )
        meminfo = tmp / "meminfo"
        meminfo.write_text("MemTotal: 131072000 kB\nMemAvailable: 98304000 kB\n", encoding="utf-8")

        ckpt_bin = _write_exec(tmp / "fake-cuda-checkpoint", _FAKE_CUDA_CHECKPOINT_PY)
        probe_bin = _write_exec(tmp / "fake-gpu-probe", _FAKE_GPU_PROBE_PY)

        os.environ["REXP_TEST_CKPT_LOG"] = str(ckpt_log)
        os.environ["REXP_TEST_CKPT_STATE"] = str(ckpt_state)
        os.environ["REXP_TEST_GPU_PROBE_JSON"] = str(probe_json)

        cfg = PreemptConfig(
            node_id="ci-node-0",
            slurm_node="ci-node-0",
            enabled_gpus=gpu_list,
            min_idle_s=min_idle_s,
            poll_interval_s=poll_interval_s,
            swap_amortization_factor=1.0,
            reclaim_cooldown_s=0.1,
            mem_reserve_mib=1024,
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
        return cfg, ckpt_log, ckpt_state, probe_json

    def test_abi_register_fidelity_10000_calls_and_flags_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            shm_path = create_shm_file(tmp / "owner.shm", state=REXP_STATE_ACTIVE, owner_pid=os.getpid())
            env = {
                **os.environ,
                "LD_PRELOAD": str(self.gate_so),
                "REXP_GATE_SHM": str(shm_path),
            }
            proc = subprocess.run(
                [str(self.harness_bin), str(self.driver_so), "abi"],
                env=env,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr} stdout={proc.stdout}")
            self.assertIn("ABI_OK", proc.stdout)

    def test_event_driven_reclaim_e2e_and_passive_frozen_borrower_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg, ckpt_log, _ckpt_state, _probe_json = self._make_daemon_env(tmp, min_idle_s=1.0, poll_interval_s=0.2)
            daemon = PreemptDaemon(cfg)
            daemon.start()
            owner_proc = None
            try:
                # Start Owner process with LD_PRELOAD=librexp_gpu_gate.so
                owner_shm = tmp / "run" / "shm" / "owner_manual.shm"
                create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
                owner_env = {
                    **os.environ,
                    "LD_PRELOAD": str(self.gate_so),
                    "REXP_GATE_SHM": str(owner_shm),
                    "REXP_GATE_SOCK": str(cfg.gate_socket_path),
                }
                owner_proc = subprocess.Popen(
                    [str(self.harness_bin), str(self.driver_so), "owner_wait_usr1"],
                    env=owner_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                _wait_line(owner_proc, "READY")

                daemon.register_owner(
                    job_id="7001",
                    gpu_index=0,
                    uid=os.getuid(),
                    pid=owner_proc.pid,
                    gpu_count=1,
                    shm_path=str(owner_shm),
                )

                # Submit Borrower running our real C harness loop under LD_PRELOAD!
                borr_cmd = f"{self.harness_bin} {self.driver_so} borrower_loop 8"
                sub = daemon.submit_borrow({"name": "ci-borrow", "command": borr_cmd, "gpuIndex": 0})
                borr_id = sub["borrowId"]

                # Manually trigger State B lending once owner idle threshold is satisfied
                daemon._trackers[0].update(0.0, 0.0, 2048.0, owner_pid=owner_proc.pid)
                daemon._trackers[0].update(10.0, 0.0, 2048.0, owner_pid=owner_proc.pid)
                with daemon._get_gpu_lock(0):
                    lent = daemon._try_lend_owner_gpu_locked(0, daemon._owners[0])
                self.assertTrue(lent)
                self.assertEqual(read_shm(owner_shm)["state"], REXP_STATE_LENT_OWNER)

                st = daemon.get_status()
                self.assertEqual(st["gpus"][0]["state"], GpuPreemptState.BORROWED_FROM_OWNER.value)
                borr_pid = st["gpus"][0]["borrowerPid"]
                self.assertIsNotNone(borr_pid)

                # Give borrower a moment to execute initial steps
                time.sleep(0.25)
                borr_tree_pids = set(daemon.get_status()["gpus"][0]["borrowerPids"]) | {int(borr_pid)}

                # Trigger Owner CUDA call -> event-driven reclaim via gate.sock + SO_PEERCRED!
                os.kill(owner_proc.pid, signal.SIGUSR1)
                _wait_line(owner_proc, "OWNER_UNBLOCKED", timeout_s=10.0)
                owner_rc = owner_proc.wait(timeout=5.0)
                self.assertEqual(owner_rc, 0)
                self.assertEqual(read_shm(owner_shm)["state"], REXP_STATE_ACTIVE)

                st_after = daemon.get_status()
                self.assertEqual(st_after["gpus"][0]["state"], GpuPreemptState.OWNER_ACTIVE.value)
                bj = next(j for j in st_after["borrowJobs"] if j["borrowId"] == borr_id)
                self.assertEqual(bj["state"], BorrowJobState.FROZEN.value)
                self.assertEqual(bj["freezeCount"], 1)
                borr_tree_pids.update(int(p) for p in (bj.get("cudaPids") or []))

                # Verify zero GATE_REJECTED spam events from frozen borrower!
                rejected = [e for e in st_after["recentEvents"] if e["event"] == "GATE_REJECTED"]
                self.assertEqual(rejected, [])

                # Release Owner -> frozen borrower must auto-resume (SIGCONT -> restore -> unlock -> shm=0) & finish rc=0!
                daemon.release_owner(0, job_id="7001")
                deadline = time.monotonic() + 10.0
                final_state = None
                while time.monotonic() < deadline:
                    daemon.poll_once()
                    st_now = daemon.get_status()
                    bj_now = next(j for j in st_now["borrowJobs"] if j["borrowId"] == borr_id)
                    final_state = bj_now["state"]
                    if final_state in (BorrowJobState.COMPLETED.value, BorrowJobState.FAILED.value):
                        break
                    time.sleep(0.1)
                self.assertEqual(final_state, BorrowJobState.COMPLETED.value)
                self.assertTrue(bj_now["everRestored"])

                # Verify checkpoint audit order: borrower frozen before owner restored
                actions = [json.loads(ln) for ln in ckpt_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                action_pairs = [(a["pid"], a["action"]) for a in actions]
                self.assertIn((owner_proc.pid, "checkpoint"), action_pairs)
                self.assertIn((owner_proc.pid, "restore"), action_pairs)
                borr_ckpt_indices = [i for i, (p, act) in enumerate(action_pairs) if p in borr_tree_pids and act == "checkpoint"]
                borr_rest_indices = [i for i, (p, act) in enumerate(action_pairs) if p in borr_tree_pids and act == "restore"]
                self.assertTrue(borr_ckpt_indices, f"Expected borrower checkpoint in {action_pairs}")
                self.assertTrue(borr_rest_indices, f"Expected borrower restore in {action_pairs}")
                self.assertLess(
                    borr_ckpt_indices[0],
                    action_pairs.index((owner_proc.pid, "restore")),
                )
            finally:
                if owner_proc is not None and owner_proc.poll() is None:
                    owner_proc.kill()
                daemon.stop()

    def test_multithread_concurrency_and_fork_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg, _ckpt_log, _ckpt_state, _probe_json = self._make_daemon_env(tmp)
            daemon = PreemptDaemon(cfg)
            daemon.start()
            proc = None
            try:
                owner_shm = tmp / "run" / "shm" / "owner_mt.shm"
                create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
                env = {
                    **os.environ,
                    "LD_PRELOAD": str(self.gate_so),
                    "REXP_GATE_SHM": str(owner_shm),
                    "REXP_GATE_SOCK": str(cfg.gate_socket_path),
                }
                proc = subprocess.Popen(
                    [str(self.harness_bin), str(self.driver_so), "threads_and_fork"],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                _wait_line(proc, "READY")
                daemon.register_owner(
                    job_id="7002",
                    gpu_index=0,
                    uid=os.getuid(),
                    pid=proc.pid,
                    gpu_count=1,
                    shm_path=str(owner_shm),
                )
                # Flip owner shm to LENT_OWNER directly and mark lent
                daemon._owners[0].lent = True
                daemon._machines[0].transition(GpuPreemptState.BORROWED_FROM_OWNER, reason="test_lent")
                write_shm_state(owner_shm, REXP_STATE_LENT_OWNER)

                # Unleash 8 concurrent threads + fork()
                os.kill(proc.pid, signal.SIGUSR1)
                _wait_line(proc, "THREADS_FORK_OK", timeout_s=10.0)
                self.assertEqual(proc.wait(timeout=5.0), 0)
            finally:
                if proc is not None and proc.poll() is None:
                    proc.kill()
                daemon.stop()

    def test_unsupported_api_reported_only_on_call_and_spoofing_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg, _ckpt_log, _ckpt_state, _probe_json = self._make_daemon_env(tmp)
            daemon = PreemptDaemon(cfg)
            daemon.start()
            proc = None
            try:
                owner_shm = tmp / "run" / "shm" / "owner_uvm.shm"
                create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
                env = {
                    **os.environ,
                    "LD_PRELOAD": str(self.gate_so),
                    "REXP_GATE_SHM": str(owner_shm),
                    "REXP_GATE_SOCK": str(cfg.gate_socket_path),
                }
                proc = subprocess.Popen(
                    [str(self.harness_bin), str(self.driver_so), "unsup_resolve_then_call"],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                _wait_line(proc, "RESOLVED")
                daemon.register_owner(
                    job_id="7003",
                    gpu_index=0,
                    uid=os.getuid(),
                    pid=proc.pid,
                    gpu_count=1,
                    shm_path=str(owner_shm),
                )

                # Resolve-only MUST NOT mark owner ineligible!
                time.sleep(0.15)
                ok_before, _ = daemon._owners[0].is_lending_eligible()
                self.assertTrue(ok_before)

                # Spoofing defense: this test process is NOT owner_pid -> ACQUIRE must be rejected!
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(5.0)
                    s.connect(str(cfg.gate_socket_path))
                    s.sendall(b"ACQUIRE cuCtxGetDevice\n")
                    reply = s.recv(128).decode("utf-8", errors="replace").strip()
                self.assertTrue(reply.startswith("ERR"), f"Expected ERR for spoofed PID, got {reply!r}")

                # Now invoke cuMemAllocManaged() -> one-shot UNSUPPORTED uvm disables State B lending!
                os.kill(proc.pid, signal.SIGUSR1)
                _wait_line(proc, "UVM_CALLED", timeout_s=10.0)
                self.assertEqual(proc.wait(timeout=5.0), 0)

                ok_after, reason_after = daemon._owners[0].is_lending_eligible()
                self.assertFalse(ok_after)
                self.assertIn("unsupported_api:uvm", reason_after or "")
            finally:
                if proc is not None and proc.poll() is None:
                    proc.kill()
                daemon.stop()

    def test_nvidia_53_suspend_before_kill_on_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg, ckpt_log, _ckpt_state, _probe_json = self._make_daemon_env(tmp)
            daemon = PreemptDaemon(cfg)
            daemon.start()
            try:
                sub = daemon.submit_borrow({"name": "cancel-me", "command": "sleep 60", "gpuIndex": 0})
                bid = sub["borrowId"]
                self.assertEqual(sub["state"], BorrowJobState.RUNNING.value)
                borr_pid = sub["job"]["pid"]
                self.assertIsNotNone(borr_pid)
                time.sleep(0.15)
                borr_tree = set(daemon.get_status()["gpus"][0]["borrowerPids"]) | {int(borr_pid)}

                res = daemon.cancel_borrow(bid)
                self.assertEqual(res["state"], BorrowJobState.CANCELLED.value)
                self.assertTrue(res["suspendBeforeKill"])

                actions = [json.loads(ln) for ln in ckpt_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                pid_actions = [a["action"] for a in actions if a["pid"] in borr_tree]
                self.assertIn("lock", pid_actions)
                self.assertIn("checkpoint", pid_actions)
                self.assertLess(pid_actions.index("lock"), pid_actions.index("checkpoint"))
            finally:
                daemon.stop()

    def test_daemon_sigkill_crash_recovery_unblocks_owner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg, _ckpt_log, _ckpt_state, _probe_json = self._make_daemon_env(tmp)
            cfg_yaml = tmp / "preempt.yaml"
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

            # Start real daemon subprocess
            d1 = subprocess.Popen(
                [sys.executable, "-m", "rexp", "preempt", "daemon", "--config", str(cfg_yaml)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            owner_proc = None
            d2 = None
            try:
                # Wait for control.sock
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and not cfg.control_socket_path.exists():
                    time.sleep(0.05)
                self.assertTrue(cfg.control_socket_path.exists())

                # Start real Owner and register it
                owner_shm = tmp / "run" / "shm" / "owner_crash.shm"
                create_shm_file(owner_shm, state=REXP_STATE_ACTIVE)
                owner_env = {
                    **os.environ,
                    "LD_PRELOAD": str(self.gate_so),
                    "REXP_GATE_SHM": str(owner_shm),
                    "REXP_GATE_SOCK": str(cfg.gate_socket_path),
                    "REXP_GATE_TIMEOUT_MS": "15000",
                }
                owner_proc = subprocess.Popen(
                    [str(self.harness_bin), str(self.driver_so), "owner_wait_usr1"],
                    env=owner_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                _wait_line(owner_proc, "READY")

                control_request(
                    cfg.control_socket_path,
                    {
                        "action": "REGISTER_OWNER",
                        "job_id": "7099",
                        "gpu_index": 0,
                        "uid": os.getuid(),
                        "pid": owner_proc.pid,
                        "shm_path": str(owner_shm),
                    },
                )
                # Flip shm=1 (simulating mid-lend crash) and SIGKILL daemon!
                write_shm_state(owner_shm, REXP_STATE_LENT_OWNER)
                os.kill(d1.pid, signal.SIGKILL)
                d1.wait(timeout=5.0)

                # Trigger Owner CUDA call while daemon is dead (gate retries!)
                os.kill(owner_proc.pid, signal.SIGUSR1)
                time.sleep(0.2)
                self.assertIsNone(owner_proc.poll())  # Still blocked waiting for daemon!

                # Restart daemon -> crash recovery detects stale shm=1, recovers & flips shm=0!
                d2 = subprocess.Popen(
                    [sys.executable, "-m", "rexp", "preempt", "daemon", "--config", str(cfg_yaml)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                _wait_line(owner_proc, "OWNER_UNBLOCKED", timeout_s=10.0)
                self.assertEqual(owner_proc.wait(timeout=5.0), 0)
                self.assertEqual(read_shm(owner_shm)["state"], REXP_STATE_ACTIVE)
            finally:
                for p in (owner_proc, d1, d2):
                    if p is not None and p.poll() is None:
                        p.kill()
                        p.wait(timeout=3.0)

    def test_real_bash_slurm_hooks_task_prolog_prolog_epilog(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg, _ckpt_log, _ckpt_state, _probe_json = self._make_daemon_env(tmp, gpus=[0, 1])
            daemon = PreemptDaemon(cfg)
            daemon.start()
            try:
                # Create thin real wrapper executable for `rexp` pointing to current interpreter
                rexp_wrapper = _write_exec(
                    tmp / "rexp",
                    f"#!/usr/bin/env bash\nexec {shlex.quote(sys.executable)} -m rexp \"$@\"\n",
                )
                hook_dir = REPO_ROOT / "tools" / "slurm-preempt"
                base_env = {
                    **os.environ,
                    "REXP_BIN": str(rexp_wrapper),
                    "REXP_PYTHON_BIN": sys.executable,
                    "REXP_PREEMPT_CONTROL_SOCK": str(cfg.control_socket_path),
                    "REXP_PREEMPT_RUNTIME_DIR": str(cfg.runtime_dir),
                    "REXP_GATE_LIB": str(self.gate_so),
                }

                # 1. Start a borrower on free GPU 0
                sub = daemon.submit_borrow({"name": "hook-borrow", "command": "sleep 60", "gpuIndex": 0})
                self.assertEqual(sub["state"], BorrowJobState.RUNNING.value)

                # 2. Run root prolog.sh for single-GPU job 8801 -> reclaims GPU 0, freezes borrower,
                #    registers owner 8801 and creates regular 0644 job_8801_gpu0.shm!
                p_prolog = subprocess.run(
                    ["bash", str(hook_dir / "prolog.sh")],
                    env={
                        **base_env,
                        "SLURM_JOB_ID": "8801",
                        "SLURM_JOB_GPUS": "0",
                        "SLURM_JOB_UID": str(os.getuid()),
                        "SLURM_NNODES": "1",
                    },
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    check=False,
                )
                self.assertEqual(p_prolog.returncode, 0, p_prolog.stderr)
                st_prolog = daemon.get_status()
                self.assertEqual(st_prolog["gpus"][0]["state"], GpuPreemptState.OWNER_ACTIVE.value)
                self.assertEqual(st_prolog["gpus"][0]["ownerJobId"], "8801")
                expected_shm = cfg.shm_dir / "job_8801_gpu0.shm"
                self.assertTrue(expected_shm.is_file())

                # 3. Run non-root task_prolog.sh with ZERO control.sock access!
                #    Verify:
                #    (a) Unmodified task_prolog.sh IGNORES untrusted job env `REXP_GATE_LIB` (P0-4 security invariant)
                p_untrusted = subprocess.run(
                    ["bash", str(hook_dir / "task_prolog.sh")],
                    env={
                        **base_env,
                        "REXP_PREEMPT_CONTROL_SOCK": "/nonexistent/control.sock",
                        "REXP_GATE_LIB": str(self.gate_so),
                        "SLURM_JOB_ID": "8801",
                        "SLURM_JOB_GPUS": "0",
                        "SLURM_NNODES": "1",
                    },
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                    check=False,
                )
                self.assertEqual(p_untrusted.returncode, 0, p_untrusted.stderr)
                self.assertNotIn(str(self.gate_so), p_untrusted.stdout)

                #    (b) With configured default GATE_LIB path pointing at built self.gate_so (non-root CI test copy),
                #        LD_PRELOAD is APPENDED to end & both PYTORCH alloc vars append expandable_segments:False!
                tp_src = (hook_dir / "task_prolog.sh").read_text(encoding="utf-8")
                tp_test = _write_exec(
                    tmp / "task_prolog_test.sh",
                    tp_src.replace(
                        'GATE_LIB="/usr/local/lib/rexp/librexp_gpu_gate.so"',
                        f'GATE_LIB={shlex.quote(str(self.gate_so))}',
                        1,
                    ),
                )
                p_single = subprocess.run(
                    ["bash", str(tp_test)],
                    env={
                        **base_env,
                        "REXP_PREEMPT_CONTROL_SOCK": "/nonexistent/control.sock",
                        "SLURM_JOB_ID": "8801",
                        "SLURM_JOB_GPUS": "0",
                        "SLURM_NNODES": "1",
                        "LD_PRELOAD": "/opt/earlier_shim.so",
                        "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128",
                        "PYTORCH_ALLOC_CONF": "garbage_collection_threshold:0.8",
                    },
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                    check=False,
                )
                self.assertEqual(p_single.returncode, 0, p_single.stderr)
                self.assertIn(f"export REXP_GATE_SHM={expected_shm}", p_single.stdout)
                self.assertIn(f"export REXP_GATE_SOCK={cfg.gate_socket_path}", p_single.stdout)
                self.assertIn("export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,expandable_segments:False", p_single.stdout)
                self.assertIn("export PYTORCH_ALLOC_CONF=garbage_collection_threshold:0.8,expandable_segments:False", p_single.stdout)
                self.assertIn(f"export LD_PRELOAD=/opt/earlier_shim.so:{self.gate_so}", p_single.stdout)

                # 4. Run epilog.sh for job 8801 -> releases owner & auto-resumes frozen borrower
                p_epi = subprocess.run(
                    ["bash", str(hook_dir / "epilog.sh")],
                    env={**base_env, "SLURM_JOB_ID": "8801", "SLURM_JOB_GPUS": "0"},
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    check=False,
                )
                self.assertEqual(p_epi.returncode, 0, p_epi.stderr)
                st_epi = daemon.get_status()
                self.assertIsNone(st_epi["gpus"][0]["ownerJobId"])
                self.assertEqual(st_epi["gpus"][0]["state"], GpuPreemptState.BORROWED_FROM_FREE.value)

                # 5. Multi-GPU reservation test (Claude P0-2): prolog.sh with SLURM_JOB_GPUS="0,1"
                #    reclaims GPU 0, reserves BOTH GPUs as OWNER_ACTIVE with lending_eligible=False,
                #    creates NO gate shm, and blocks any new/frozen borrower from running until epilog!
                p_multi_prolog = subprocess.run(
                    ["bash", str(hook_dir / "prolog.sh")],
                    env={
                        **base_env,
                        "SLURM_JOB_ID": "8802",
                        "SLURM_JOB_GPUS": "0,1",
                        "SLURM_JOB_UID": str(os.getuid()),
                        "SLURM_NNODES": "1",
                    },
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    check=False,
                )
                self.assertEqual(p_multi_prolog.returncode, 0, p_multi_prolog.stderr)
                st_m = daemon.get_status()
                for g_i in (0, 1):
                    self.assertEqual(st_m["gpus"][g_i]["state"], GpuPreemptState.OWNER_ACTIVE.value)
                    self.assertEqual(st_m["gpus"][g_i]["ownerJobId"], "8802")
                    self.assertFalse(st_m["gpus"][g_i]["eligible"])
                self.assertFalse((cfg.shm_dir / "job_8802_gpu0.shm").exists())

                # task_prolog.sh MUST emit nothing for multi-GPU job 8802
                p_multi_tp = subprocess.run(
                    ["bash", str(hook_dir / "task_prolog.sh")],
                    env={**base_env, "SLURM_JOB_ID": "8802", "SLURM_JOB_GPUS": "0,1", "SLURM_NNODES": "1"},
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                    check=False,
                )
                self.assertEqual(p_multi_tp.returncode, 0)
                self.assertEqual(p_multi_tp.stdout.strip(), "")

                # Submitting a borrower while multi-GPU 8802 holds GPUs 0,1 MUST stay QUEUED (NEVER start!)
                sub_q = daemon.submit_borrow({"name": "blocked-by-multigpu", "command": "sleep 30", "gpuIndex": 1})
                self.assertEqual(sub_q["state"], BorrowJobState.QUEUED.value)

                # Epilog for 8802 frees both GPUs and allows queued/frozen borrowers to run again
                p_multi_epi = subprocess.run(
                    ["bash", str(hook_dir / "epilog.sh")],
                    env={**base_env, "SLURM_JOB_ID": "8802", "SLURM_JOB_GPUS": "0,1"},
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    check=False,
                )
                self.assertEqual(p_multi_epi.returncode, 0, p_multi_epi.stderr)
                daemon.cancel_borrow(sub["borrowId"])
                daemon.cancel_borrow(sub_q["borrowId"])
            finally:
                daemon.stop()

    def test_checkpointed_state_b_gate_never_fails_open_into_libcuda(self) -> None:
        """P0 regression: when shm->checkpointed == 1, timeout MUST NOT fail-open into libcuda!"""
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            missing_sock = tmp / "offline_gate.sock"

            # Part A: checkpointed=1 (State B) -> stays blocked past 250ms timeout until daemon clears state=0
            shm_b = create_shm_file(tmp / "state_b.shm", state=REXP_STATE_LENT_OWNER, checkpointed=True)
            proc_b = subprocess.Popen(
                [str(self.harness_bin), str(self.driver_so), "owner_wait_usr1"],
                env={
                    **os.environ,
                    "LD_PRELOAD": str(self.gate_so),
                    "REXP_GATE_SHM": str(shm_b),
                    "REXP_GATE_SOCK": str(missing_sock),
                    "REXP_GATE_TIMEOUT_MS": "250",
                },
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                _wait_line(proc_b, "READY")
                os.kill(proc_b.pid, signal.SIGUSR1)
                # Wait well past 250ms timeout: MUST STILL BE BLOCKED!
                time.sleep(0.65)
                self.assertIsNone(proc_b.poll(), "State B checkpointed owner MUST NOT fail-open past timeout!")

                # Now simulate daemon completing restore & flipping state=0, checkpointed=0
                write_shm_state(shm_b, REXP_STATE_ACTIVE, checkpointed=False)
                _wait_line(proc_b, "OWNER_UNBLOCKED", timeout_s=5.0)
                self.assertEqual(proc_b.wait(timeout=5.0), 0)
            finally:
                if proc_b.poll() is None:
                    proc_b.kill()
                    proc_b.wait(timeout=3.0)

            # Part B: checkpointed=0 (State A) -> fails open safely after 250ms timeout
            shm_a = create_shm_file(tmp / "state_a.shm", state=REXP_STATE_LENT_OWNER, checkpointed=False)
            proc_a = subprocess.Popen(
                [str(self.harness_bin), str(self.driver_so), "owner_wait_usr1"],
                env={
                    **os.environ,
                    "LD_PRELOAD": str(self.gate_so),
                    "REXP_GATE_SHM": str(shm_a),
                    "REXP_GATE_SOCK": str(missing_sock),
                    "REXP_GATE_TIMEOUT_MS": "250",
                },
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                _wait_line(proc_a, "READY")
                os.kill(proc_a.pid, signal.SIGUSR1)
                _wait_line(proc_a, "OWNER_UNBLOCKED", timeout_s=5.0)
                self.assertEqual(proc_a.wait(timeout=5.0), 0)
            finally:
                if proc_a.poll() is None:
                    proc_a.kill()
                    proc_a.wait(timeout=3.0)

    def test_child_process_cuda_tree_checkpoint_and_drain_guard_exemption(self) -> None:
        """P0 regression: borrower child CUDA process (not outer /bin/sh) is checkpointed & exempted by DrainGuard."""
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg, ckpt_log, _ckpt_state, probe_json = self._make_daemon_env(tmp, gpus=[0], poll_interval_s=60.0)
            daemon = PreemptDaemon(cfg)
            daemon.start()
            try:
                child_pid_file = tmp / "child.pid"
                child_cmd = (
                    f"{shlex.quote(sys.executable)} -c "
                    f"\"import os, pathlib, time; pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid())); time.sleep(60)\" "
                    "; echo done"
                )
                sub = daemon.submit_borrow({"name": "tree-borrow", "command": child_cmd, "gpuIndex": 0})
                bid = sub["borrowId"]
                shell_pid = int(sub["job"]["pid"])

                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not child_pid_file.is_file():
                    time.sleep(0.05)
                self.assertTrue(child_pid_file.is_file(), "Expected child python process to write its PID")
                child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
                self.assertNotEqual(child_pid, shell_pid)

                # Advertise the child PID as the live CUDA compute process on GPU 0
                probe_json.write_text(
                    json.dumps(
                        {
                            "gpus": [{"index": 0, "util": 80, "memUsedMiB": 4096, "memTotalMiB": 32768, "uuid": "GPU-0"}],
                            "procs": [{"uuid": "GPU-0", "pid": child_pid, "usedMemoryMiB": 4096, "name": "python"}],
                        }
                    ),
                    encoding="utf-8",
                )
                daemon.poll_once()

                st = daemon.get_status()
                self.assertIn(child_pid, st["activeBorrowerPids"])
                self.assertIn(child_pid, st["gpus"][0]["borrowerPids"])

                # Verify SingleGpuDrainGuard exempts the child CUDA PID via activeBorrowerPids!
                store = TelemetryStore(sqlite_path=":memory:")
                try:
                    class _DummySched:
                        def is_available(self) -> bool:
                            return True
                        def drain_gpu(self, *_a, **_kw) -> None:
                            raise AssertionError("DrainGuard must NOT drain managed borrower child PID!")
                        def resume_gpu(self, *_a, **_kw) -> None:
                            pass

                    guard = SingleGpuDrainGuard(_DummySched())
                    res = guard.reconcile_node(
                        "ci-node-0",
                        gpus=[
                            {
                                "index": 0,
                                "uuid": "GPU-0",
                                "util": 80,
                                "memUsedMiB": 4096,
                                "processes": [{"pid": child_pid, "name": "python", "user": "borrower", "usedMiB": 4096}],
                            }
                        ],
                        slurm_nodes=[{"name": "ci-node-0", "gpusTotal": 1, "allocatedGpuIndices": [], "drainedGpus": []}],
                        slurm_jobs=[],
                        exempt_pids=set(st["activeBorrowerPids"]),
                    )
                    self.assertEqual(res["actions"], [])
                    self.assertEqual(res["gpuOwners"]["0"]["source"], "preempt_borrower")
                finally:
                    store.close()

                # Reclaim GPU 0 -> cuda-checkpoint MUST target child_pid (NOT outer /bin/sh)!
                daemon.reclaim_gpu(0, reason="tree_reclaim")
                actions = [json.loads(ln) for ln in ckpt_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                ckpt_pids = [a["pid"] for a in actions if a["action"] == "checkpoint"]
                self.assertIn(child_pid, ckpt_pids)
                self.assertNotIn(shell_pid, ckpt_pids)

                daemon.cancel_borrow(bid)
            finally:
                daemon.stop()

    def test_prolog_timeout_fails_closed_without_killing_borrower_and_multigpu_rollback(self) -> None:
        """P0 regression: prolog.sh fails closed (exit 1) on TIMEOUT_ERROR without SIGKILLing borrowers, cleans orphans only on TRANSPORT_ERROR, and rolls back partial multi-GPU registrations."""
        hook_dir = REPO_ROOT / "tools" / "slurm-preempt"
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            sys_log = tmp / "systemctl.log"
            _write_exec(
                bin_dir / "systemctl",
                f"#!/usr/bin/env bash\n"
                f"echo \"$*\" >> {shlex.quote(str(sys_log))}\n"
                f"if [ \"${{1:-}}\" = \"list-units\" ]; then\n"
                f"  echo 'rexp-borrow-orphan.scope loaded active running orphan'\n"
                f"fi\n"
                f"exit 0\n",
            )
            rexp_wrapper = _write_exec(
                tmp / "rexp",
                f"#!/usr/bin/env bash\nexec {shlex.quote(sys.executable)} -m rexp \"$@\"\n",
            )

            # Part 1: Real slow AF_UNIX socket (simulating live daemon mid-checkpoint) -> TIMEOUT_ERROR -> exit 1 & ZERO systemctl kill!
            slow_sock = tmp / "slow.sock"
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(slow_sock))
            srv.listen(4)
            stop_slow = threading.Event()
            accepted_conns: list[socket.socket] = []

            def _slow_accept() -> None:
                srv.settimeout(0.2)
                while not stop_slow.is_set():
                    try:
                        c, _ = srv.accept()
                        accepted_conns.append(c)
                    except socket.timeout:
                        continue
                    except OSError:
                        break

            t_slow = threading.Thread(target=_slow_accept, daemon=True)
            t_slow.start()
            try:
                p_to = subprocess.run(
                    ["bash", str(hook_dir / "prolog.sh")],
                    env={
                        **os.environ,
                        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
                        "REXP_BIN": str(rexp_wrapper),
                        "REXP_PREEMPT_CONTROL_SOCK": str(slow_sock),
                        "REXP_PREEMPT_RECLAIM_TIMEOUT": "1",
                        "SLURM_JOB_ID": "9900",
                        "SLURM_JOB_GPUS": "0",
                        "SLURM_JOB_UID": str(os.getuid()),
                        "SLURM_NNODES": "1",
                    },
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    check=False,
                )
                self.assertEqual(p_to.returncode, 1, f"TIMEOUT_ERROR must fail closed: {p_to.stderr}")
                self.assertIn("TIMEOUT_ERROR", p_to.stderr)
                self.assertNotIn("TRANSPORT_ERROR", p_to.stderr)
                self.assertFalse(
                    sys_log.exists() and "SIGKILL" in sys_log.read_text(encoding="utf-8"),
                    "prolog.sh MUST NOT SIGKILL live borrowers on TIMEOUT_ERROR!",
                )
            finally:
                stop_slow.set()
                for c in accepted_conns:
                    try:
                        c.close()
                    except OSError:
                        pass
                srv.close()
                t_slow.join(timeout=2.0)

            # Part 2a (P1-17): Stale AF_UNIX socket with LIVE daemon PID -> ConnectionRefused MUST classify as TIMEOUT_ERROR (exit 1, ZERO SIGKILL)!
            stale_sock = tmp / "stale.sock"
            dead_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            dead_srv.bind(str(stale_sock))
            dead_srv.listen(1)
            dead_srv.close()
            stale_pid_file = tmp / "rexp-preemptd.pid"
            stale_pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
            sys_log.unlink(missing_ok=True)

            p_alive_refused = subprocess.run(
                ["bash", str(hook_dir / "prolog.sh")],
                env={
                    **os.environ,
                    "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
                    "REXP_BIN": str(rexp_wrapper),
                    "REXP_PREEMPT_CONTROL_SOCK": str(stale_sock),
                    "SLURM_JOB_ID": "9901",
                    "SLURM_JOB_GPUS": "0",
                    "SLURM_JOB_UID": str(os.getuid()),
                    "SLURM_NNODES": "1",
                },
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(p_alive_refused.returncode, 1, p_alive_refused.stderr)
            self.assertIn("TIMEOUT_ERROR", p_alive_refused.stderr)
            self.assertFalse(
                sys_log.exists() and "SIGKILL" in sys_log.read_text(encoding="utf-8"),
                "prolog.sh MUST NOT SIGKILL borrowers on ECONNREFUSED while daemon PID is alive!",
            )

            # Part 2b: Genuine stale AF_UNIX socket with CONFIRMED DEAD daemon PID -> TRANSPORT_ERROR -> clean orphans & exit 0!
            p_exited = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(0)"])
            p_exited.wait(timeout=5.0)
            stale_pid_file.write_text(f"{p_exited.pid}\n", encoding="utf-8")
            sys_log.unlink(missing_ok=True)

            p_stale = subprocess.run(
                ["bash", str(hook_dir / "prolog.sh")],
                env={
                    **os.environ,
                    "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
                    "REXP_BIN": str(rexp_wrapper),
                    "REXP_PREEMPT_CONTROL_SOCK": str(stale_sock),
                    "SLURM_JOB_ID": "9901",
                    "SLURM_JOB_GPUS": "0",
                    "SLURM_JOB_UID": str(os.getuid()),
                    "SLURM_NNODES": "1",
                },
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(p_stale.returncode, 0, p_stale.stderr)
            self.assertTrue(sys_log.is_file(), "Expected stale-socket TRANSPORT_ERROR to clean orphan borrow scopes")
            self.assertIn("kill --signal=SIGKILL rexp-borrow-orphan.scope", sys_log.read_text(encoding="utf-8"))

            # Part 3: Multi-GPU partial register-owner failure -> rolls back already-registered GPU 0 via preempt release & exits 1!
            cfg, _ckpt_log, _ckpt_state, _probe_json = self._make_daemon_env(tmp / "d", gpus=[0, 1])
            daemon = PreemptDaemon(cfg)
            daemon.start()
            try:
                p_rb = subprocess.run(
                    ["bash", str(hook_dir / "prolog.sh")],
                    env={
                        **os.environ,
                        "REXP_BIN": str(rexp_wrapper),
                        "REXP_PREEMPT_CONTROL_SOCK": str(cfg.control_socket_path),
                        "SLURM_JOB_ID": "9902",
                        "SLURM_JOB_GPUS": "0,999",
                        "SLURM_JOB_UID": str(os.getuid()),
                        "SLURM_NNODES": "1",
                    },
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    check=False,
                )
                self.assertEqual(p_rb.returncode, 1, f"Expected exit 1 on GPU 999 register failure: {p_rb.stderr}")
                st = daemon.get_status()
                g0 = next(g for g in st["gpus"] if g["index"] == 0)
                self.assertEqual(g0["state"], GpuPreemptState.IDLE_FREE.value)
                self.assertIsNone(g0["ownerJobId"], "GPU 0 must be rolled back instead of staying stuck in OWNER_ACTIVE!")
                events = daemon.db.list_events(limit=20)
                self.assertTrue(
                    any(e.event == "RELEASE_OWNER" and e.owner_job_id == "9902" and e.gpu_index == 0 for e in events)
                )
            finally:
                daemon.stop()

    def test_freeze_resume_signals_setsid_child_process_tree(self) -> None:
        """P1 regression: SIGSTOP/SIGCONT signals full process tree including children that called setsid()."""
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg, _ckpt_log, _ckpt_state, probe_json = self._make_daemon_env(tmp, gpus=[0], poll_interval_s=60.0)
            daemon = PreemptDaemon(cfg)
            daemon.start()
            try:
                child_pid_file = tmp / "setsid_child.pid"
                tick_file = tmp / "setsid_tick.txt"
                child_script = tmp / "setsid_worker.py"
                child_script.write_text(
                    "import os, pathlib, subprocess, sys, time\n"
                    f"pf = pathlib.Path({str(child_pid_file)!r})\n"
                    f"tf = pathlib.Path({str(tick_file)!r})\n"
                    "if len(sys.argv) > 1 and sys.argv[1] == 'child':\n"
                    "    os.setsid()\n"
                    "    pf.write_text(str(os.getpid()), encoding='utf-8')\n"
                    "    n = 0\n"
                    "    while True:\n"
                    "        n += 1\n"
                    "        tf.write_text(str(n), encoding='utf-8')\n"
                    "        time.sleep(0.03)\n"
                    "p = subprocess.Popen([sys.executable, __file__, 'child'])\n"
                    "p.wait()\n",
                    encoding="utf-8",
                )
                sub = daemon.submit_borrow(
                    {"name": "setsid-borrow", "command": f"{shlex.quote(sys.executable)} {shlex.quote(str(child_script))}", "gpuIndex": 0}
                )
                bid = sub["borrowId"]
                job = daemon._borrow_jobs[bid]

                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not (child_pid_file.is_file() and tick_file.is_file()):
                    time.sleep(0.05)
                self.assertTrue(child_pid_file.is_file(), "Expected setsid child to start")
                child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
                self.assertNotEqual(os.getpgid(child_pid), job.pgid, "Child must be in a distinct PGID via setsid()")

                probe_json.write_text(
                    json.dumps(
                        {
                            "gpus": [{"index": 0, "util": 50, "memUsedMiB": 1024, "memTotalMiB": 32768, "uuid": "GPU-0"}],
                            "procs": [{"uuid": "GPU-0", "pid": child_pid, "usedMemoryMiB": 1024, "name": "python"}],
                        }
                    ),
                    encoding="utf-8",
                )
                daemon.poll_once()

                # Reclaim GPU 0 -> freezes borrower (SIGSTOP must reach setsid child_pid!)
                daemon.reclaim_gpu(0, reason="freeze_setsid")

                def _proc_state(pid: int) -> str:
                    txt = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
                    return txt[txt.rfind(")") + 2 :].split()[0]

                stop_deadline = time.monotonic() + 3.0
                while time.monotonic() < stop_deadline and _proc_state(child_pid) != "T":
                    time.sleep(0.05)
                self.assertEqual(_proc_state(child_pid), "T", "setsid() child MUST be SIGSTOPped ('T') on freeze!")

                # Resume borrower via free GPU dispatch -> SIGCONT must resume setsid child_pid!
                probe_json.write_text(
                    json.dumps(
                        {
                            "gpus": [{"index": 0, "util": 0, "memUsedMiB": 0, "memTotalMiB": 32768, "uuid": "GPU-0"}],
                            "procs": [],
                        }
                    ),
                    encoding="utf-8",
                )
                tick_before = int(tick_file.read_text(encoding="utf-8").strip())
                daemon.poll_once()

                resume_deadline = time.monotonic() + 5.0
                advanced = False
                while time.monotonic() < resume_deadline:
                    cur_val = int(tick_file.read_text(encoding="utf-8").strip() or "0")
                    if cur_val > tick_before and _proc_state(child_pid) != "T":
                        advanced = True
                        break
                    time.sleep(0.05)
                self.assertTrue(advanced, "setsid() child MUST be SIGCONTed and resume progress!")

                daemon.cancel_borrow(bid)
                from rexp.preempt.daemon import _pid_alive

                reap_deadline = time.monotonic() + 5.0
                while time.monotonic() < reap_deadline and _pid_alive(child_pid):
                    time.sleep(0.05)
                self.assertFalse(
                    _pid_alive(child_pid),
                    "setsid() child MUST be reaped by _terminate_borrower_tree on cancel_borrow!",
                )
            finally:
                daemon.stop()

    def test_daemon_stop_restores_borrowed_from_owner_checkpointed_gpu(self) -> None:
        """P1-3 regression: PreemptDaemon.stop() terminates active borrower, restores checkpointed State B owner, and resets shm to ACTIVE(checkpointed=0)."""
        from rexp.preempt.daemon import _pid_alive

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg, ckpt_log, _ckpt_state, probe_json = self._make_daemon_env(tmp, gpus=[0], min_idle_s=1.0, poll_interval_s=60.0)
            daemon = PreemptDaemon(cfg)
            daemon.start()
            owner_proc: subprocess.Popen[str] | None = None
            try:
                reg = daemon.register_owner(job_id="7701", gpu_index=0, uid=os.getuid())
                owner_shm = Path(reg["shmPath"])
                owner_proc = subprocess.Popen(
                    [str(self.harness_bin), str(self.driver_so), "owner_wait_usr1"],
                    env={
                        **os.environ,
                        "LD_PRELOAD": str(self.gate_so),
                        "REXP_GATE_SHM": str(owner_shm),
                        "REXP_GATE_SOCK": str(cfg.gate_socket_path),
                        "SLURM_JOB_ID": "7701",
                    },
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                _wait_line(owner_proc, "READY")
                daemon.register_owner(job_id="7701", gpu_index=0, uid=os.getuid(), pid=owner_proc.pid)

                probe_json.write_text(
                    json.dumps(
                        {
                            "gpus": [{"index": 0, "util": 0, "memUsedMiB": 2048, "memTotalMiB": 32768, "uuid": "GPU-0"}],
                            "procs": [{"uuid": "GPU-0", "pid": owner_proc.pid, "usedMemoryMiB": 2048, "name": "owner"}],
                        }
                    ),
                    encoding="utf-8",
                )
                daemon.poll_once()

                sub = daemon.submit_borrow({"name": "stop-restore-borrow", "command": "sleep 60", "gpuIndex": 0})
                bid = sub["borrowId"]
                owner = daemon._owners[0]
                owner.vram_mib = 2048
                lent_ok = daemon._try_lend_owner_gpu_locked(0, owner)
                self.assertTrue(lent_ok, "Expected State B lend to succeed")

                borr_job = daemon._borrow_jobs[bid]
                borr_pid = borr_job.pid
                self.assertIsNotNone(borr_pid)
                self.assertTrue(_pid_alive(borr_pid))
                self.assertEqual(daemon._machines[0].state, GpuPreemptState.BORROWED_FROM_OWNER)
                self.assertTrue(owner.checkpointed)
                shm_lent = read_shm(owner_shm)
                self.assertEqual(shm_lent["state"], REXP_STATE_LENT_OWNER)
                self.assertEqual(shm_lent["checkpointed"], 1)

                # Stop daemon cleanly while GPU 0 is BORROWED_FROM_OWNER with checkpointed State B owner!
                daemon.stop()

                # 1. Borrower must be terminated
                reap_deadline = time.monotonic() + 5.0
                while time.monotonic() < reap_deadline and _pid_alive(borr_pid):
                    time.sleep(0.05)
                self.assertFalse(_pid_alive(borr_pid), "Borrower process must be terminated on daemon.stop()")

                # 2. Owner must have been restored via cuda-checkpoint and shm reset to ACTIVE(checkpointed=0)
                actions = [json.loads(ln) for ln in ckpt_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                owner_actions = [a["action"] for a in actions if a["pid"] == owner_proc.pid]
                self.assertIn("restore", owner_actions)
                self.assertIn("unlock", owner_actions)

                shm_after = read_shm(owner_shm)
                self.assertEqual(shm_after["state"], REXP_STATE_ACTIVE)
                self.assertEqual(shm_after["checkpointed"], 0)
                self.assertFalse(cfg.gate_socket_path.exists())

                # 3. Owner process can proceed with CUDA calls even after daemon stopped!
                os.kill(owner_proc.pid, signal.SIGUSR1)
                _wait_line(owner_proc, "OWNER_UNBLOCKED", timeout_s=5.0)
                self.assertEqual(owner_proc.wait(timeout=5.0), 0)
            finally:
                if owner_proc is not None and owner_proc.poll() is None:
                    owner_proc.kill()
                    owner_proc.wait(timeout=3.0)
                if daemon._running:
                    daemon.stop()


if __name__ == "__main__":
    unittest.main()
