/*
 * librexp_gpu_gate.c — Zero-app-change LD_PRELOAD CUDA Driver Gate for REXP.
 *
 * Intercepts CUDA Driver API symbols resolved via PLT, dlsym(), cuGetProcAddress(),
 * and cuGetProcAddress_v2() using a compile-time read-only .text static trampoline
 * table (2048 slots on x86_64; portable C fallback on non-x86_64).
 *
 * Security & correctness invariants:
 * - Job process maps REXP_GATE_SHM strictly O_RDONLY / PROT_READ (64-byte RexpGateShm).
 * - Fast path (state == 0): 5-7 instructions (~1.5 ns), lock-free, preserves ALL SysV
 *   x86_64 argument registers (rdi, rsi, rdx, rcx, r8, r9, rax, xmm0..xmm7) & stack.
 * - Slow path:
 *     state == 1 (LENT_OWNER): sends "ACQUIRE <sym>\n" over REXP_GATE_SOCK (verified by
 *       daemon via kernel SO_PEERCRED), retries across daemon restarts up to timeout.
 *     state == 2 (FROZEN_BORROWER): passive usleep(10000) wait until state == 0 (zero
 *       socket spam on SIGCONT during cuda-checkpoint restore).
 * - Runtime unsupported-API one-shot reporting (cuMemAllocManaged, cuIpcGetMemHandle,
 *   cuIpcOpenMemHandle, cuCtxEnablePeerAccess, ncclCommInitRank, ncclCommInitAll) fires
 *   ONLY upon actual invocation — NEVER at dlsym/cuGetProcAddress resolution time.
 * - pthread_atfork handlers prevent mutex deadlocks in forked DataLoader workers.
 *
 * Build:
 *   gcc -shared -fPIC -O2 -Wall -Wextra -Werror librexp_gpu_gate.c \
 *       -o librexp_gpu_gate.so -ldl -lpthread
 */

#define _GNU_SOURCE

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define REXP_GATE_SHM_SIZE         64u
#define REXP_GATE_SHM_MAGIC        0x50584552u /* "REXP" little-endian */
#define REXP_GATE_SHM_VERSION      1u

#define REXP_STATE_ACTIVE          0u
#define REXP_STATE_LENT_OWNER      1u
#define REXP_STATE_FROZEN_BORROWER 2u

#define REXP_MAX_SLOTS             2048
#define REXP_UNSUP_SLOTS           64
#define REXP_TOTAL_SLOTS           (REXP_MAX_SLOTS + REXP_UNSUP_SLOTS)

#define REXP_DEFAULT_TIMEOUT_MS    60000L
#define REXP_SYM_NAME_MAX          64

typedef struct __attribute__((packed, aligned(4))) RexpGateShm {
    uint8_t  state;        /* offset 0: 0=ACTIVE, 1=LENT_OWNER, 2=FROZEN_BORROWER */
    uint8_t  version;      /* offset 1: 1 */
    uint8_t  checkpointed; /* offset 2: 0=not checkpointed (State A), 1=checkpointed (State B) */
    uint8_t  reserved0;    /* offset 3: 0 */
    uint32_t magic;        /* offset 4..7: 0x50584552 */
    uint32_t owner_pid;    /* offset 8..11 */
    uint32_t generation;   /* offset 12..15 */
    uint8_t  pad[48];      /* offset 16..63 */
} RexpGateShm;

_Static_assert(sizeof(RexpGateShm) == REXP_GATE_SHM_SIZE, "RexpGateShm must be exactly 64 bytes");
_Static_assert(offsetof(RexpGateShm, generation) == 12, "generation must be 4-byte aligned at offset 12");

typedef int (*cu_get_proc_addr_v1_fn)(const char *, void **, int, uint64_t);
typedef int (*cu_get_proc_addr_v2_fn)(const char *, void **, int, uint64_t, int *);
typedef void *(*dlsym_fn_t)(void *, const char *);

/* Internal globals referenced by .text trampolines (strictly hidden visibility). */
__attribute__((visibility("hidden"), used))
const volatile uint8_t *g_rexp_state = NULL;

__attribute__((visibility("hidden"), used))
void *g_rexp_slots[REXP_TOTAL_SLOTS];

__attribute__((visibility("hidden"), used))
uint8_t g_rexp_unsup_fired[REXP_UNSUP_SLOTS];

__attribute__((visibility("hidden"), used))
void rexp_gate_slow_acquire(int slot_idx);

#if defined(__x86_64__)
extern void *const g_rexp_stub_table[REXP_MAX_SLOTS] __attribute__((visibility("hidden")));
extern void *const g_rexp_unsup_stub_table[REXP_UNSUP_SLOTS] __attribute__((visibility("hidden")));
extern const char g_rexp_stubs_start[] __attribute__((visibility("hidden")));
extern const char g_rexp_stubs_end[] __attribute__((visibility("hidden")));
#endif

static const RexpGateShm *g_rexp_shm = NULL;
static char g_rexp_slot_names[REXP_TOTAL_SLOTS][REXP_SYM_NAME_MAX];
static const char *g_rexp_unsup_flags[REXP_UNSUP_SLOTS];
#if defined(__x86_64__)
static int g_rexp_slot_count = 0;
static int g_rexp_unsup_count = 0;
#endif

static char g_rexp_sock_path[256];
static long g_rexp_timeout_ms = REXP_DEFAULT_TIMEOUT_MS;
static atomic_uint_fast32_t g_unsup_reported_mask = 0;
static atomic_long g_unsup_last_fail_ms[6];
static atomic_int g_timeout_logged = 0;
static atomic_int g_ckpt_blocked_logged = 0;
static atomic_int g_sticky_failopen = 0;
static atomic_uint_fast32_t g_sticky_failopen_gen = 0;
#if defined(__x86_64__)
static atomic_int g_slots_exhausted_logged = 0;
static atomic_int g_unsup_slots_exhausted_logged = 0;
#else
static atomic_int g_non_x86_warned = 0;
#endif

static pthread_mutex_t g_slot_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_acquire_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_dlsym_once = PTHREAD_ONCE_INIT;
static pthread_once_t g_atfork_once = PTHREAD_ONCE_INIT;
static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;

static dlsym_fn_t g_real_dlsym = NULL;
static cu_get_proc_addr_v1_fn g_real_cuGetProcAddress = NULL;
static cu_get_proc_addr_v2_fn g_real_cuGetProcAddress_v2 = NULL;

#define REXP_MAX_DL_HANDLES 8
static void *g_dl_handles[REXP_MAX_DL_HANDLES];

static void rexp_remember_dl_handle(void *handle) {
    if (!handle || handle == RTLD_DEFAULT || handle == RTLD_NEXT) {
        return;
    }
    for (int i = 0; i < REXP_MAX_DL_HANDLES; ++i) {
        void *cur = __atomic_load_n(&g_dl_handles[i], __ATOMIC_ACQUIRE);
        if (cur == handle) {
            return;
        }
        if (cur == NULL) {
            void *expected = NULL;
            if (__atomic_compare_exchange_n(
                    &g_dl_handles[i], &expected, handle, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
                return;
            }
            if (expected == handle) {
                return;
            }
        }
    }
}

static __thread int tls_in_dlsym = 0;

/* Forward declarations of direct PLT exports & hooks. */
int cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags);
int cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *symbolStatus);
int cuInit(unsigned int flags);
int cuCtxSynchronize(void);
int cuStreamSynchronize(void *hStream);
int cuEventSynchronize(void *hEvent);
int cuLaunchKernel(
    void *f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes, void *hStream, void **kernelParams, void **extra);
int cuLaunchKernelEx(const void *config, void *f, void **kernelParams, void **extra);
int cuMemAlloc_v2(uint64_t *dptr, size_t bytesize);
int cuMemcpyHtoD_v2(uint64_t dstDevice, const void *srcHost, size_t ByteCount);
int cuMemcpyDtoH_v2(void *dstHost, uint64_t srcDevice, size_t ByteCount);
int cuMemcpyHtoDAsync_v2(uint64_t dstDevice, const void *srcHost, size_t ByteCount, void *hStream);
int cuMemcpyDtoHAsync_v2(void *dstHost, uint64_t srcDevice, size_t ByteCount, void *hStream);
int cuCtxGetDevice(int *device);
int cuDevicePrimaryCtxRetain(void **pctx, int dev);
int cuMemAllocManaged(uint64_t *dptr, size_t bytesize, unsigned int flags);
int cuIpcGetMemHandle(void *pHandle, uint64_t dptr);
typedef struct {
    char reserved[64];
} rexp_cu_ipc_mem_handle_t;
int cuIpcOpenMemHandle(uint64_t *pdptr, rexp_cu_ipc_mem_handle_t handle, unsigned int flags);
int cuIpcOpenMemHandle_v2(uint64_t *pdptr, rexp_cu_ipc_mem_handle_t handle, unsigned int flags);
int cuMemCreate(uint64_t *handle, size_t size, const void *prop, unsigned long long flags);
int cuMemMap(uint64_t ptr, size_t size, size_t offset, uint64_t handle, unsigned long long flags);
int cuMemExportToShareableHandle(void *shareableHandle, uint64_t handle, int handleType, unsigned long long flags);
int cuCtxEnablePeerAccess(void *peerContext, unsigned int flags);
typedef struct {
    char internal[128];
} rexp_nccl_unique_id_t;
int ncclCommInitRank(void **comm, int nranks, rexp_nccl_unique_id_t commId, int rank);
int ncclCommInitAll(void **comm, int ndev, const int *devlist);

/* --------------------------------------------------------------------------
 * Bootstrap & fork safety
 * -------------------------------------------------------------------------- */

static void rexp_atfork_prepare(void) {
    pthread_mutex_lock(&g_slot_mu);
    pthread_mutex_lock(&g_acquire_mu);
}

static void rexp_atfork_parent(void) {
    pthread_mutex_unlock(&g_acquire_mu);
    pthread_mutex_unlock(&g_slot_mu);
}

static void rexp_atfork_child(void) {
    (void)pthread_mutex_init(&g_acquire_mu, NULL);
    (void)pthread_mutex_init(&g_slot_mu, NULL);
}

static void init_atfork_once(void) {
    pthread_atfork(rexp_atfork_prepare, rexp_atfork_parent, rexp_atfork_child);
}

static void init_real_dlsym(void) {
    g_real_dlsym = (dlsym_fn_t)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    if (!g_real_dlsym) {
        g_real_dlsym = (dlsym_fn_t)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.17");
    }
    if (!g_real_dlsym) {
        g_real_dlsym = (dlsym_fn_t)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
    }
}

static dlsym_fn_t get_real_dlsym(void) {
    pthread_once(&g_dlsym_once, init_real_dlsym);
    return g_real_dlsym;
}

static long monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (long)(ts.tv_sec * 1000L + ts.tv_nsec / 1000000L);
}

static int rexp_parse_positive_long(const char *s, long *out) {
    if (!s || s[0] == '\0' || !out) {
        return 0;
    }
    long val = 0;
    for (const char *p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return 0;
        }
        int d = *p - '0';
        if (val > (600000L - d) / 10L) {
            return 0;
        }
        val = val * 10L + d;
    }
    *out = val;
    return 1;
}

static void rexp_gate_init_impl(void) {
    pthread_once(&g_atfork_once, init_atfork_once);

    const char *sock_env = getenv("REXP_GATE_SOCK");
    if (sock_env && sock_env[0] != '\0') {
        snprintf(g_rexp_sock_path, sizeof(g_rexp_sock_path), "%.255s", sock_env);
    }

    const char *timeout_env = getenv("REXP_GATE_TIMEOUT_MS");
    if (timeout_env && timeout_env[0] != '\0') {
        long val = 0;
        if (rexp_parse_positive_long(timeout_env, &val) && val >= 100L && val <= 600000L) {
            g_rexp_timeout_ms = val;
        }
    }

    const char *shm_env = getenv("REXP_GATE_SHM");
    if (!shm_env || shm_env[0] == '\0') {
        return;
    }

    int fd = open(shm_env, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < REXP_GATE_SHM_SIZE) {
        close(fd);
        return;
    }

    void *mapped = mmap(NULL, REXP_GATE_SHM_SIZE, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        return;
    }

    const RexpGateShm *shm = (const RexpGateShm *)mapped;
    if (shm->magic != REXP_GATE_SHM_MAGIC || shm->version != REXP_GATE_SHM_VERSION) {
        munmap(mapped, REXP_GATE_SHM_SIZE);
        return;
    }

    g_rexp_shm = shm;
    __atomic_store_n(&g_rexp_state, (const volatile uint8_t *)&shm->state, __ATOMIC_RELEASE);
#if !defined(__x86_64__)
    if (!atomic_exchange(&g_non_x86_warned, 1)) {
        fprintf(stderr,
                "[librexp_gpu_gate] WARNING: non-x86_64 architecture; dynamic trampoline interception disabled; only direct PLT hooks are active\n");
    }
#endif
}

static void rexp_gate_init_once(void) {
    pthread_once(&g_init_once, rexp_gate_init_impl);
}

__attribute__((constructor))
static void rexp_gate_ctor(void) {
    get_real_dlsym();
    rexp_gate_init_once();
}

/* --------------------------------------------------------------------------
 * Symbol classification & self-pointer guards
 * -------------------------------------------------------------------------- */

static const char *rexp_unsup_flag_for_sym(const char *sym) {
    if (!sym) {
        return NULL;
    }
    if (strcmp(sym, "cuMemAllocManaged") == 0) {
        return "uvm";
    }
    if (strcmp(sym, "cuIpcGetMemHandle") == 0 ||
        strcmp(sym, "cuIpcOpenMemHandle") == 0 ||
        strcmp(sym, "cuIpcOpenMemHandle_v2") == 0) {
        return "ipc";
    }
    if (strcmp(sym, "cuCtxEnablePeerAccess") == 0) {
        return "p2p";
    }
    if (strcmp(sym, "ncclCommInitRank") == 0 || strcmp(sym, "ncclCommInitAll") == 0) {
        return "nccl";
    }
    if (strcmp(sym, "cuMemCreate") == 0 ||
        strcmp(sym, "cuMemMap") == 0 ||
        strcmp(sym, "cuMemExportToShareableHandle") == 0) {
        return "vmm";
    }
    return NULL;
}

static int rexp_unsup_idx_for_flag(const char *flag) {
    if (!flag) {
        return 5;
    }
    if (strcmp(flag, "uvm") == 0)  return 0;
    if (strcmp(flag, "ipc") == 0)  return 1;
    if (strcmp(flag, "p2p") == 0)  return 2;
    if (strcmp(flag, "nccl") == 0) return 3;
    if (strcmp(flag, "vmm") == 0)  return 4;
    return 5;
}

static int rexp_should_wrap_cuda_sym(const char *sym) {
    if (!sym || sym[0] != 'c' || sym[1] != 'u') {
        return 0;
    }
    if (sym[2] < 'A' || sym[2] > 'Z') {
        return 0;
    }
    if (strcmp(sym, "cuGetErrorName") == 0 ||
        strcmp(sym, "cuGetErrorString") == 0 ||
        strcmp(sym, "cuDriverGetVersion") == 0 ||
        strcmp(sym, "cuGetProcAddress") == 0 ||
        strcmp(sym, "cuGetProcAddress_v2") == 0 ||
        strcmp(sym, "cuGetExportTable") == 0 ||
        strncmp(sym, "cuCheckpoint", 12) == 0) {
        return 0;
    }
    return 1;
}

static int is_self_pointer(const void *ptr) {
    if (!ptr) {
        return 0;
    }
#if defined(__x86_64__)
    uintptr_t p = (uintptr_t)ptr;
    if (p >= (uintptr_t)g_rexp_stubs_start && p < (uintptr_t)g_rexp_stubs_end) {
        return 1;
    }
#endif
    const uintptr_t self_fns[] = {
        (uintptr_t)cuGetProcAddress,
        (uintptr_t)cuGetProcAddress_v2,
        (uintptr_t)cuInit,
        (uintptr_t)cuCtxSynchronize,
        (uintptr_t)cuStreamSynchronize,
        (uintptr_t)cuEventSynchronize,
        (uintptr_t)cuLaunchKernel,
        (uintptr_t)cuLaunchKernelEx,
        (uintptr_t)cuMemAlloc_v2,
        (uintptr_t)cuMemcpyHtoD_v2,
        (uintptr_t)cuMemcpyDtoH_v2,
        (uintptr_t)cuMemcpyHtoDAsync_v2,
        (uintptr_t)cuMemcpyDtoHAsync_v2,
        (uintptr_t)cuCtxGetDevice,
        (uintptr_t)cuDevicePrimaryCtxRetain,
        (uintptr_t)cuMemAllocManaged,
        (uintptr_t)cuIpcGetMemHandle,
        (uintptr_t)cuIpcOpenMemHandle,
        (uintptr_t)cuIpcOpenMemHandle_v2,
        (uintptr_t)cuMemCreate,
        (uintptr_t)cuMemMap,
        (uintptr_t)cuMemExportToShareableHandle,
        (uintptr_t)cuCtxEnablePeerAccess,
        (uintptr_t)ncclCommInitRank,
        (uintptr_t)ncclCommInitAll,
    };
    uintptr_t target = (uintptr_t)ptr;
    for (size_t i = 0; i < sizeof(self_fns) / sizeof(self_fns[0]); ++i) {
        if (target == self_fns[i]) {
            return 1;
        }
    }
    return 0;
}

/* --------------------------------------------------------------------------
 * Unix domain socket helpers (gate.sock)
 * -------------------------------------------------------------------------- */

static int rexp_connect_gate_sock(long snd_timeout_ms, long rcv_timeout_ms) {
    if (g_rexp_sock_path[0] == '\0') {
        return -1;
    }

    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        return -1;
    }

    struct timeval tv_snd;
    tv_snd.tv_sec = snd_timeout_ms / 1000L;
    tv_snd.tv_usec = (snd_timeout_ms % 1000L) * 1000L;
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv_snd, sizeof(tv_snd));

    struct timeval tv_rcv;
    tv_rcv.tv_sec = rcv_timeout_ms / 1000L;
    tv_rcv.tv_usec = (rcv_timeout_ms % 1000L) * 1000L;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv_rcv, sizeof(tv_rcv));

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    size_t sock_len = strlen(g_rexp_sock_path);
    if (sock_len >= sizeof(addr.sun_path)) {
        close(fd);
        errno = ENAMETOOLONG;
        return -1;
    }
    memcpy(addr.sun_path, g_rexp_sock_path, sock_len + 1);

    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        int saved = errno;
        close(fd);
        errno = saved;
        return -1;
    }
    return fd;
}

static int rexp_report_unsupported_once(const char *flag) {
    if (!flag || flag[0] == '\0') {
        return 1;
    }
    int saved_errno = errno;
    int idx = rexp_unsup_idx_for_flag(flag);
    unsigned int bit = (1u << (unsigned int)idx);
    if (atomic_load_explicit(&g_unsup_reported_mask, memory_order_acquire) & bit) {
        errno = saved_errno;
        return 1;
    }

    long now_ms = monotonic_ms();
    long last_fail = atomic_load_explicit(&g_unsup_last_fail_ms[idx], memory_order_acquire);
    if (last_fail > 0 && now_ms > 0 && (now_ms - last_fail) < 500L) {
        errno = saved_errno;
        return 0;
    }

    rexp_gate_init_once();
    int fd = rexp_connect_gate_sock(500L, 500L);
    if (fd < 0) {
        atomic_store_explicit(&g_unsup_last_fail_ms[idx], now_ms > 0 ? now_ms : 1L, memory_order_release);
        errno = saved_errno;
        return 0;
    }
    int ok = 0;
    char msg[128];
    int n = snprintf(msg, sizeof(msg), "UNSUPPORTED %.32s\n", flag);
    if (n > 0 && (size_t)n < sizeof(msg)) {
        ssize_t sent = send(fd, msg, (size_t)n, MSG_NOSIGNAL);
        if (sent == (ssize_t)n) {
            char reply[64];
            ssize_t r = recv(fd, reply, sizeof(reply) - 1, 0);
            if (r >= 2) {
                reply[r] = '\0';
                if (strncmp(reply, "OK", 2) == 0) {
                    ok = 1;
                }
            }
        }
    }
    close(fd);

    if (ok) {
        atomic_fetch_or_explicit(&g_unsup_reported_mask, bit, memory_order_release);
    } else {
        atomic_store_explicit(&g_unsup_last_fail_ms[idx], now_ms > 0 ? now_ms : 1L, memory_order_release);
    }
    errno = saved_errno;
    return ok;
}

static void rexp_gate_wait_if_needed(const char *sym_name) {
    int saved_errno = errno;
    rexp_gate_init_once();
    const volatile uint8_t *st_ptr = __atomic_load_n(&g_rexp_state, __ATOMIC_ACQUIRE);
    if (!st_ptr || !g_rexp_shm || g_rexp_shm->magic != REXP_GATE_SHM_MAGIC) {
        errno = saved_errno;
        return;
    }

    const char *label = (sym_name && sym_name[0] != '\0') ? sym_name : "cuda";

    for (;;) {
        uint8_t st = __atomic_load_n(st_ptr, __ATOMIC_ACQUIRE);
        if (st == REXP_STATE_ACTIVE) {
            atomic_store_explicit(&g_sticky_failopen, 0, memory_order_release);
            atomic_store_explicit(&g_sticky_failopen_gen, 0, memory_order_relaxed);
            atomic_store_explicit(&g_timeout_logged, 0, memory_order_release);
            atomic_store_explicit(&g_ckpt_blocked_logged, 0, memory_order_release);
            errno = saved_errno;
            return;
        }
        if (st == REXP_STATE_FROZEN_BORROWER) {
            /* Passive wait while borrower is frozen/restoring — zero socket spam. */
            usleep(10000);
            continue;
        }
        if (st != REXP_STATE_LENT_OWNER) {
            errno = saved_errno;
            return;
        }

        /* Sticky fail-open ONLY allowed when NOT checkpointed (State A) and same lend generation. */
        uint32_t cur_gen = __atomic_load_n(&g_rexp_shm->generation, __ATOMIC_ACQUIRE);
        if (atomic_load_explicit(&g_sticky_failopen, memory_order_acquire) &&
            atomic_load_explicit(&g_sticky_failopen_gen, memory_order_acquire) == cur_gen &&
            __atomic_load_n(&g_rexp_shm->checkpointed, __ATOMIC_ACQUIRE) == 0) {
            errno = saved_errno;
            return;
        }

        pthread_mutex_lock(&g_acquire_mu);
        st = __atomic_load_n(st_ptr, __ATOMIC_ACQUIRE);
        if (st == REXP_STATE_ACTIVE) {
            atomic_store_explicit(&g_sticky_failopen, 0, memory_order_release);
            atomic_store_explicit(&g_sticky_failopen_gen, 0, memory_order_relaxed);
            atomic_store_explicit(&g_timeout_logged, 0, memory_order_release);
            atomic_store_explicit(&g_ckpt_blocked_logged, 0, memory_order_release);
            pthread_mutex_unlock(&g_acquire_mu);
            errno = saved_errno;
            return;
        }
        if (st == REXP_STATE_FROZEN_BORROWER) {
            pthread_mutex_unlock(&g_acquire_mu);
            continue;
        }
        cur_gen = __atomic_load_n(&g_rexp_shm->generation, __ATOMIC_ACQUIRE);
        if (atomic_load_explicit(&g_sticky_failopen, memory_order_acquire)) {
            if (atomic_load_explicit(&g_sticky_failopen_gen, memory_order_acquire) == cur_gen &&
                __atomic_load_n(&g_rexp_shm->checkpointed, __ATOMIC_ACQUIRE) == 0) {
                pthread_mutex_unlock(&g_acquire_mu);
                errno = saved_errno;
                return;
            }
            /* New lend generation or transitioned to checkpointed: automatically invalidate sticky fail-open! */
            atomic_store_explicit(&g_sticky_failopen, 0, memory_order_release);
            atomic_store_explicit(&g_sticky_failopen_gen, 0, memory_order_relaxed);
            atomic_store_explicit(&g_timeout_logged, 0, memory_order_release);
        }

        long start_ms = monotonic_ms();
        long deadline_ms = start_ms + g_rexp_timeout_ms;
        long backoff_us = 25000;
        int unblocked = 0;

        while (__atomic_load_n(st_ptr, __ATOMIC_ACQUIRE) == REXP_STATE_LENT_OWNER) {
            long now_ms = monotonic_ms();
            long rem_ms = deadline_ms - now_ms;
            if (rem_ms <= 0) {
                uint8_t is_ckpt = __atomic_load_n(&g_rexp_shm->checkpointed, __ATOMIC_ACQUIRE);
                if (is_ckpt == 0) {
                    uint32_t failopen_gen = __atomic_load_n(&g_rexp_shm->generation, __ATOMIC_ACQUIRE);
                    atomic_store_explicit(&g_sticky_failopen_gen, failopen_gen, memory_order_release);
                    atomic_store_explicit(&g_sticky_failopen, 1, memory_order_release);
                    int already = atomic_exchange(&g_timeout_logged, 1);
                    if (!already) {
                        fprintf(stderr,
                                "[librexp_gpu_gate] REXP_GATE_TIMEOUT_MS (%ldms) expired waiting on %s; failing open (State A)\n",
                                g_rexp_timeout_ms, label);
                    }
                    unblocked = 1;
                    break;
                }
                /* State B (checkpointed in driver): NEVER enter libcuda.so.1 (guaranteed #59 SIGSEGV)! */
                int already_ckpt = atomic_exchange(&g_ckpt_blocked_logged, 1);
                if (!already_ckpt) {
                    fprintf(stderr,
                            "[librexp_gpu_gate] ERROR: REXP_GATE_TIMEOUT_MS (%ldms) expired while checkpointed (State B) on %s; refusing fail-open to prevent SIGSEGV, retrying ACQUIRE\n",
                            g_rexp_timeout_ms, label);
                }
                deadline_ms = now_ms + g_rexp_timeout_ms;
                usleep(250000);
                continue;
            }

            long rcv_ms = rem_ms < 30000L ? rem_ms : 30000L;
            long snd_ms = rem_ms < 5000L ? rem_ms : 5000L;
            int fd = rexp_connect_gate_sock(snd_ms, rcv_ms);
            if (fd < 0) {
                int err = errno;
                if (err == ENOENT || err == ECONNREFUSED || err == EAGAIN || err == EINTR) {
                    usleep((useconds_t)backoff_us);
                    if (backoff_us < 200000) {
                        backoff_us *= 2;
                    }
                    continue;
                }
                usleep(50000);
                continue;
            }

            char req[128];
            int req_len = snprintf(req, sizeof(req), "ACQUIRE %.63s\n", label);
            if (req_len <= 0 || (size_t)req_len >= sizeof(req)) {
                close(fd);
                break;
            }

            ssize_t sent = send(fd, req, (size_t)req_len, MSG_NOSIGNAL);
            if (sent != req_len) {
                close(fd);
                usleep(50000);
                continue;
            }

            char resp[128];
            ssize_t nread = recv(fd, resp, sizeof(resp) - 1, 0);
            close(fd);

            if (nread > 0) {
                resp[nread] = '\0';
                if (strncmp(resp, "OK", 2) == 0) {
                    /* Daemon sets state=0 before replying OK; brief spin if visibility lags. */
                    for (int spins = 0; spins < 50; ++spins) {
                        if (__atomic_load_n(st_ptr, __ATOMIC_ACQUIRE) == REXP_STATE_ACTIVE) {
                            break;
                        }
                        usleep(1000);
                    }
                    if (__atomic_load_n(st_ptr, __ATOMIC_ACQUIRE) == REXP_STATE_ACTIVE) {
                        atomic_store_explicit(&g_sticky_failopen, 0, memory_order_release);
                        atomic_store_explicit(&g_sticky_failopen_gen, 0, memory_order_relaxed);
                        atomic_store_explicit(&g_timeout_logged, 0, memory_order_release);
                        atomic_store_explicit(&g_ckpt_blocked_logged, 0, memory_order_release);
                        unblocked = 1;
                        break;
                    }
                    if (__atomic_load_n(&g_rexp_shm->checkpointed, __ATOMIC_ACQUIRE) == 0) {
                        unblocked = 1;
                        break;
                    }
                    usleep(50000);
                    continue;
                }
                if (strncmp(resp, "FAILOPEN", 8) == 0) {
                    uint8_t is_ckpt = __atomic_load_n(&g_rexp_shm->checkpointed, __ATOMIC_ACQUIRE);
                    if (is_ckpt == 0) {
                        uint32_t failopen_gen = __atomic_load_n(&g_rexp_shm->generation, __ATOMIC_ACQUIRE);
                        atomic_store_explicit(&g_sticky_failopen_gen, failopen_gen, memory_order_release);
                        atomic_store_explicit(&g_sticky_failopen, 1, memory_order_release);
                        int already = atomic_exchange(&g_timeout_logged, 1);
                        if (!already) {
                            fprintf(stderr,
                                    "[librexp_gpu_gate] daemon replied FAILOPEN for %s (State A); proceeding\n",
                                    label);
                        }
                        unblocked = 1;
                        break;
                    }
                    int already_ckpt = atomic_exchange(&g_ckpt_blocked_logged, 1);
                    if (!already_ckpt) {
                        fprintf(stderr,
                                "[librexp_gpu_gate] ERROR: daemon replied FAILOPEN while checkpointed (State B) on %s; refusing fail-open, retrying ACQUIRE\n",
                                label);
                    }
                    usleep(250000);
                    continue;
                }
            }

            /* Daemon crashed/restarted mid-request or temporary error — retry until deadline. */
            usleep(50000);
        }

        if (__atomic_load_n(st_ptr, __ATOMIC_ACQUIRE) == REXP_STATE_ACTIVE) {
            atomic_store_explicit(&g_sticky_failopen, 0, memory_order_release);
            atomic_store_explicit(&g_sticky_failopen_gen, 0, memory_order_relaxed);
            atomic_store_explicit(&g_timeout_logged, 0, memory_order_release);
            atomic_store_explicit(&g_ckpt_blocked_logged, 0, memory_order_release);
        }

        pthread_mutex_unlock(&g_acquire_mu);
        if (unblocked) {
            errno = saved_errno;
            return;
        }
    }
}

__attribute__((visibility("hidden"), used))
void rexp_gate_slow_acquire(int slot_idx) {
    int saved_errno = errno;
    const char *sym_name = "cuda";
    if (slot_idx >= REXP_MAX_SLOTS && slot_idx < REXP_TOTAL_SLOTS) {
        int u = slot_idx - REXP_MAX_SLOTS;
        if (rexp_report_unsupported_once(g_rexp_unsup_flags[u])) {
            __atomic_store_n(&g_rexp_unsup_fired[u], 1u, __ATOMIC_RELEASE);
        }
        sym_name = g_rexp_slot_names[slot_idx];
    } else if (slot_idx >= 0 && slot_idx < REXP_MAX_SLOTS) {
        sym_name = g_rexp_slot_names[slot_idx];
    }
    rexp_gate_wait_if_needed(sym_name);
    errno = saved_errno;
}

/* --------------------------------------------------------------------------
 * Slot allocation & trampoline wrapping (deduplicated strictly by real_ptr)
 * -------------------------------------------------------------------------- */

static void *rexp_wrap_ptr(const char *sym, void *real_ptr) {
    if (!real_ptr || is_self_pointer(real_ptr)) {
        return real_ptr;
    }
#if defined(__x86_64__)
    pthread_mutex_lock(&g_slot_mu);
    for (int i = 0; i < g_rexp_slot_count; ++i) {
        if (g_rexp_slots[i] == real_ptr) {
            void *stub = g_rexp_stub_table[i];
            pthread_mutex_unlock(&g_slot_mu);
            return stub;
        }
    }
    if (g_rexp_slot_count >= REXP_MAX_SLOTS) {
        pthread_mutex_unlock(&g_slot_mu);
        if (!atomic_exchange(&g_slots_exhausted_logged, 1)) {
            fprintf(stderr,
                    "[librexp_gpu_gate] WARNING: trampoline slot table full (%d slots); %s left unwrapped\n",
                    REXP_MAX_SLOTS, sym ? sym : "?");
        }
        return real_ptr;
    }
    int idx = g_rexp_slot_count;
    g_rexp_slots[idx] = real_ptr;
    snprintf(g_rexp_slot_names[idx], REXP_SYM_NAME_MAX, "%.63s", sym ? sym : "cuda");
    g_rexp_slot_count = idx + 1;
    void *stub = g_rexp_stub_table[idx];
    pthread_mutex_unlock(&g_slot_mu);
    return stub;
#else
    (void)sym;
    return real_ptr;
#endif
}

static void *rexp_wrap_unsup_ptr(const char *sym, void *real_ptr) {
    if (!real_ptr || is_self_pointer(real_ptr)) {
        return real_ptr;
    }
    const char *flag = rexp_unsup_flag_for_sym(sym);
    if (!flag) {
        return rexp_wrap_ptr(sym, real_ptr);
    }
#if defined(__x86_64__)
    pthread_mutex_lock(&g_slot_mu);
    for (int u = 0; u < g_rexp_unsup_count; ++u) {
        if (g_rexp_slots[REXP_MAX_SLOTS + u] == real_ptr) {
            void *stub = g_rexp_unsup_stub_table[u];
            pthread_mutex_unlock(&g_slot_mu);
            return stub;
        }
    }
    if (g_rexp_unsup_count >= REXP_UNSUP_SLOTS) {
        pthread_mutex_unlock(&g_slot_mu);
        if (!atomic_exchange(&g_unsup_slots_exhausted_logged, 1)) {
            fprintf(stderr,
                    "[librexp_gpu_gate] WARNING: unsupported-API trampoline table full (%d slots); falling back to standard gate trampoline for %s\n",
                    REXP_UNSUP_SLOTS, sym ? sym : "?");
        }
        return rexp_wrap_ptr(sym, real_ptr);
    }
    int u = g_rexp_unsup_count;
    int slot = REXP_MAX_SLOTS + u;
    g_rexp_slots[slot] = real_ptr;
    g_rexp_unsup_flags[u] = flag;
    __atomic_store_n(&g_rexp_unsup_fired[u], 0u, __ATOMIC_RELEASE);
    snprintf(g_rexp_slot_names[slot], REXP_SYM_NAME_MAX, "%.63s", sym ? sym : "unsup");
    g_rexp_unsup_count = u + 1;
    void *stub = g_rexp_unsup_stub_table[u];
    pthread_mutex_unlock(&g_slot_mu);
    return stub;
#else
    (void)sym;
    return real_ptr;
#endif
}

/* --------------------------------------------------------------------------
 * Recursive cuGetProcAddress & cuGetProcAddress_v2 interception
 * -------------------------------------------------------------------------- */

static void rexp_wrap_proc_address(const char *symbol, void **pfn, int cudaVersion) {
    if (!symbol || !pfn || !*pfn) {
        return;
    }
    void *fn = *pfn;
    if (is_self_pointer(fn)) {
        return;
    }

    if (strcmp(symbol, "cuGetProcAddress_v2") == 0) {
        __atomic_store_n(&g_real_cuGetProcAddress_v2, (cu_get_proc_addr_v2_fn)(uintptr_t)fn, __ATOMIC_RELEASE);
        *pfn = (void *)(uintptr_t)cuGetProcAddress_v2;
        return;
    }
    if (strcmp(symbol, "cuGetProcAddress") == 0) {
        if (cudaVersion >= 12000) {
            __atomic_store_n(&g_real_cuGetProcAddress_v2, (cu_get_proc_addr_v2_fn)(uintptr_t)fn, __ATOMIC_RELEASE);
            *pfn = (void *)(uintptr_t)cuGetProcAddress_v2;
        } else {
            __atomic_store_n(&g_real_cuGetProcAddress, (cu_get_proc_addr_v1_fn)(uintptr_t)fn, __ATOMIC_RELEASE);
            *pfn = (void *)(uintptr_t)cuGetProcAddress;
        }
        return;
    }
    if (rexp_unsup_flag_for_sym(symbol) != NULL) {
        *pfn = rexp_wrap_unsup_ptr(symbol, fn);
        return;
    }
    if (rexp_should_wrap_cuda_sym(symbol)) {
        *pfn = rexp_wrap_ptr(symbol, fn);
    }
}

static void *resolve_next_sym(const char *name) {
    dlsym_fn_t rdlsym = get_real_dlsym();
    if (!rdlsym) {
        return NULL;
    }
    void *fn = rdlsym(RTLD_NEXT, name);
    if (fn && !is_self_pointer(fn)) {
        return fn;
    }
    /* Search RTLD_LOCAL driver/NCCL handles previously seen via dlsym(). */
    for (int i = 0; i < REXP_MAX_DL_HANDLES; ++i) {
        void *dh = __atomic_load_n(&g_dl_handles[i], __ATOMIC_ACQUIRE);
        if (!dh) {
            break;
        }
        fn = rdlsym(dh, name);
        if (fn && !is_self_pointer(fn)) {
            return fn;
        }
    }
    /* Fallback for RTLD_LOCAL-loaded libcuda.so.1 (invisible to RTLD_NEXT). */
    void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (h) {
        fn = rdlsym(h, name);
        dlclose(h);
        if (fn && !is_self_pointer(fn)) {
            return fn;
        }
    }
    return NULL;
}

int cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags) {
    rexp_gate_init_once();
    cu_get_proc_addr_v1_fn real_fn = __atomic_load_n(&g_real_cuGetProcAddress, __ATOMIC_ACQUIRE);
    if (!real_fn) {
        void *found = resolve_next_sym("cuGetProcAddress");
        if (found) {
            real_fn = (cu_get_proc_addr_v1_fn)(uintptr_t)found;
            __atomic_store_n(&g_real_cuGetProcAddress, real_fn, __ATOMIC_RELEASE);
        }
    }
    if (!real_fn) {
        return 500; /* CUDA_ERROR_NOT_FOUND */
    }
    int rc = real_fn(symbol, pfn, cudaVersion, flags);
    if (rc == 0 && pfn && *pfn) {
        rexp_wrap_proc_address(symbol, pfn, cudaVersion);
    }
    return rc;
}

int cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *symbolStatus) {
    rexp_gate_init_once();
    cu_get_proc_addr_v2_fn real_fn = __atomic_load_n(&g_real_cuGetProcAddress_v2, __ATOMIC_ACQUIRE);
    if (!real_fn) {
        void *found = resolve_next_sym("cuGetProcAddress_v2");
        if (found) {
            real_fn = (cu_get_proc_addr_v2_fn)(uintptr_t)found;
            __atomic_store_n(&g_real_cuGetProcAddress_v2, real_fn, __ATOMIC_RELEASE);
        }
    }
    if (!real_fn) {
        return 500; /* CUDA_ERROR_NOT_FOUND */
    }
    int rc = real_fn(symbol, pfn, cudaVersion, flags, symbolStatus);
    if (rc == 0 && pfn && *pfn) {
        rexp_wrap_proc_address(symbol, pfn, cudaVersion);
    }
    return rc;
}

/* --------------------------------------------------------------------------
 * dlsym interception
 * -------------------------------------------------------------------------- */

void *dlsym(void *handle, const char *symbol) {
    dlsym_fn_t rdlsym = get_real_dlsym();
    if (!rdlsym) {
        return NULL;
    }

    void *res = rdlsym(handle, symbol);
    const char *volatile sym_v = symbol;
    const char *sym = sym_v;
    if (!res || !sym || tls_in_dlsym) {
        return res;
    }

    tls_in_dlsym = 1;
    rexp_gate_init_once();

    if (is_self_pointer(res)) {
        tls_in_dlsym = 0;
        return res;
    }

    if (strcmp(sym, "cuGetProcAddress_v2") == 0) {
        rexp_remember_dl_handle(handle);
        __atomic_store_n(&g_real_cuGetProcAddress_v2, (cu_get_proc_addr_v2_fn)(uintptr_t)res, __ATOMIC_RELEASE);
        tls_in_dlsym = 0;
        return (void *)(uintptr_t)cuGetProcAddress_v2;
    }
    if (strcmp(sym, "cuGetProcAddress") == 0) {
        rexp_remember_dl_handle(handle);
        __atomic_store_n(&g_real_cuGetProcAddress, (cu_get_proc_addr_v1_fn)(uintptr_t)res, __ATOMIC_RELEASE);
        tls_in_dlsym = 0;
        return (void *)(uintptr_t)cuGetProcAddress;
    }

    if (rexp_unsup_flag_for_sym(sym) != NULL) {
        rexp_remember_dl_handle(handle);
        void *wrapped = rexp_wrap_unsup_ptr(sym, res);
        tls_in_dlsym = 0;
        return wrapped;
    }

    if (rexp_should_wrap_cuda_sym(sym)) {
        rexp_remember_dl_handle(handle);
        void *wrapped = rexp_wrap_ptr(sym, res);
        tls_in_dlsym = 0;
        return wrapped;
    }

    tls_in_dlsym = 0;
    return res;
}

/* --------------------------------------------------------------------------
 * Direct PLT wrappers for core CUDA Driver APIs & unsupported APIs
 * -------------------------------------------------------------------------- */

typedef int (*rexp_cu_init_fn)(unsigned int);
typedef int (*rexp_cu_ctx_sync_fn)(void);
typedef int (*rexp_cu_ptr_fn)(void *);
typedef int (*rexp_cu_launch_fn)(
    void *, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, void *, void **, void **);
typedef int (*rexp_cu_launch_ex_fn)(const void *, void *, void **, void **);
typedef int (*rexp_cu_mem_alloc_fn)(uint64_t *, size_t);
typedef int (*rexp_cu_memcpy_htod_fn)(uint64_t, const void *, size_t);
typedef int (*rexp_cu_memcpy_dtoh_fn)(void *, uint64_t, size_t);
typedef int (*rexp_cu_memcpy_htod_async_fn)(uint64_t, const void *, size_t, void *);
typedef int (*rexp_cu_memcpy_dtoh_async_fn)(void *, uint64_t, size_t, void *);
typedef int (*rexp_cu_ctx_get_dev_fn)(int *);
typedef int (*rexp_cu_prim_ctx_retain_fn)(void **, int);
typedef int (*rexp_cu_mem_alloc_managed_fn)(uint64_t *, size_t, unsigned int);
typedef int (*rexp_cu_ipc_get_fn)(void *, uint64_t);
typedef int (*rexp_cu_ipc_open_fn)(uint64_t *, rexp_cu_ipc_mem_handle_t, unsigned int);
typedef int (*rexp_cu_mem_create_fn)(uint64_t *, size_t, const void *, unsigned long long);
typedef int (*rexp_cu_mem_map_fn)(uint64_t, size_t, size_t, uint64_t, unsigned long long);
typedef int (*rexp_cu_mem_export_fn)(void *, uint64_t, int, unsigned long long);
typedef int (*rexp_cu_p2p_fn)(void *, unsigned int);
typedef int (*rexp_nccl_init_rank_fn)(void **, int, rexp_nccl_unique_id_t, int);
typedef int (*rexp_nccl_init_all_fn)(void **, int, const int *);

#define REXP_RESOLVE_OR_FAIL(fn_var, fn_typedef, sym_str)           \
    static fn_typedef fn_var = NULL;                                \
    fn_typedef _f = __atomic_load_n(&fn_var, __ATOMIC_ACQUIRE);     \
    if (!_f) {                                                      \
        void *_p = resolve_next_sym(sym_str);                       \
        if (_p) {                                                   \
            _f = (fn_typedef)(uintptr_t)_p;                         \
            __atomic_store_n(&fn_var, _f, __ATOMIC_RELEASE);        \
        }                                                           \
    }                                                               \
    if (!_f) {                                                      \
        return 500;                                                 \
    }

int cuInit(unsigned int flags) {
    rexp_gate_wait_if_needed("cuInit");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_init_fn, "cuInit");
    return _f(flags);
}

int cuCtxSynchronize(void) {
    rexp_gate_wait_if_needed("cuCtxSynchronize");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_ctx_sync_fn, "cuCtxSynchronize");
    return _f();
}

int cuStreamSynchronize(void *hStream) {
    rexp_gate_wait_if_needed("cuStreamSynchronize");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_ptr_fn, "cuStreamSynchronize");
    return _f(hStream);
}

int cuEventSynchronize(void *hEvent) {
    rexp_gate_wait_if_needed("cuEventSynchronize");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_ptr_fn, "cuEventSynchronize");
    return _f(hEvent);
}

int cuLaunchKernel(
    void *f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes, void *hStream, void **kernelParams, void **extra) {
    rexp_gate_wait_if_needed("cuLaunchKernel");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_launch_fn, "cuLaunchKernel");
    return _f(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
              sharedMemBytes, hStream, kernelParams, extra);
}

int cuLaunchKernelEx(const void *config, void *f, void **kernelParams, void **extra) {
    rexp_gate_wait_if_needed("cuLaunchKernelEx");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_launch_ex_fn, "cuLaunchKernelEx");
    return _f(config, f, kernelParams, extra);
}

int cuMemAlloc_v2(uint64_t *dptr, size_t bytesize) {
    rexp_gate_wait_if_needed("cuMemAlloc_v2");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_mem_alloc_fn, "cuMemAlloc_v2");
    return _f(dptr, bytesize);
}

int cuMemcpyHtoD_v2(uint64_t dstDevice, const void *srcHost, size_t ByteCount) {
    rexp_gate_wait_if_needed("cuMemcpyHtoD_v2");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_memcpy_htod_fn, "cuMemcpyHtoD_v2");
    return _f(dstDevice, srcHost, ByteCount);
}

int cuMemcpyDtoH_v2(void *dstHost, uint64_t srcDevice, size_t ByteCount) {
    rexp_gate_wait_if_needed("cuMemcpyDtoH_v2");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_memcpy_dtoh_fn, "cuMemcpyDtoH_v2");
    return _f(dstHost, srcDevice, ByteCount);
}

int cuMemcpyHtoDAsync_v2(uint64_t dstDevice, const void *srcHost, size_t ByteCount, void *hStream) {
    rexp_gate_wait_if_needed("cuMemcpyHtoDAsync_v2");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_memcpy_htod_async_fn, "cuMemcpyHtoDAsync_v2");
    return _f(dstDevice, srcHost, ByteCount, hStream);
}

int cuMemcpyDtoHAsync_v2(void *dstHost, uint64_t srcDevice, size_t ByteCount, void *hStream) {
    rexp_gate_wait_if_needed("cuMemcpyDtoHAsync_v2");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_memcpy_dtoh_async_fn, "cuMemcpyDtoHAsync_v2");
    return _f(dstHost, srcDevice, ByteCount, hStream);
}

int cuCtxGetDevice(int *device) {
    rexp_gate_wait_if_needed("cuCtxGetDevice");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_ctx_get_dev_fn, "cuCtxGetDevice");
    return _f(device);
}

int cuDevicePrimaryCtxRetain(void **pctx, int dev) {
    rexp_gate_wait_if_needed("cuDevicePrimaryCtxRetain");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_prim_ctx_retain_fn, "cuDevicePrimaryCtxRetain");
    return _f(pctx, dev);
}

/* Runtime unsupported-API PLT wrappers (fire one-shot UNSUPPORTED ONLY when called). */

int cuMemAllocManaged(uint64_t *dptr, size_t bytesize, unsigned int flags) {
    (void)rexp_report_unsupported_once("uvm");
    rexp_gate_wait_if_needed("cuMemAllocManaged");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_mem_alloc_managed_fn, "cuMemAllocManaged");
    return _f(dptr, bytesize, flags);
}

int cuIpcGetMemHandle(void *pHandle, uint64_t dptr) {
    (void)rexp_report_unsupported_once("ipc");
    rexp_gate_wait_if_needed("cuIpcGetMemHandle");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_ipc_get_fn, "cuIpcGetMemHandle");
    return _f(pHandle, dptr);
}

int cuIpcOpenMemHandle(uint64_t *pdptr, rexp_cu_ipc_mem_handle_t handle, unsigned int flags) {
    (void)rexp_report_unsupported_once("ipc");
    rexp_gate_wait_if_needed("cuIpcOpenMemHandle");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_ipc_open_fn, "cuIpcOpenMemHandle");
    return _f(pdptr, handle, flags);
}

int cuIpcOpenMemHandle_v2(uint64_t *pdptr, rexp_cu_ipc_mem_handle_t handle, unsigned int flags) {
    (void)rexp_report_unsupported_once("ipc");
    rexp_gate_wait_if_needed("cuIpcOpenMemHandle_v2");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_ipc_open_fn, "cuIpcOpenMemHandle_v2");
    return _f(pdptr, handle, flags);
}

int cuMemCreate(uint64_t *handle, size_t size, const void *prop, unsigned long long flags) {
    (void)rexp_report_unsupported_once("vmm");
    rexp_gate_wait_if_needed("cuMemCreate");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_mem_create_fn, "cuMemCreate");
    return _f(handle, size, prop, flags);
}

int cuMemMap(uint64_t ptr, size_t size, size_t offset, uint64_t handle, unsigned long long flags) {
    (void)rexp_report_unsupported_once("vmm");
    rexp_gate_wait_if_needed("cuMemMap");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_mem_map_fn, "cuMemMap");
    return _f(ptr, size, offset, handle, flags);
}

int cuMemExportToShareableHandle(void *shareableHandle, uint64_t handle, int handleType, unsigned long long flags) {
    (void)rexp_report_unsupported_once("vmm");
    rexp_gate_wait_if_needed("cuMemExportToShareableHandle");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_mem_export_fn, "cuMemExportToShareableHandle");
    return _f(shareableHandle, handle, handleType, flags);
}

int cuCtxEnablePeerAccess(void *peerContext, unsigned int flags) {
    (void)rexp_report_unsupported_once("p2p");
    rexp_gate_wait_if_needed("cuCtxEnablePeerAccess");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_cu_p2p_fn, "cuCtxEnablePeerAccess");
    return _f(peerContext, flags);
}

int ncclCommInitRank(void **comm, int nranks, rexp_nccl_unique_id_t commId, int rank) {
    (void)rexp_report_unsupported_once("nccl");
    rexp_gate_wait_if_needed("ncclCommInitRank");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_nccl_init_rank_fn, "ncclCommInitRank");
    return _f(comm, nranks, commId, rank);
}

int ncclCommInitAll(void **comm, int ndev, const int *devlist) {
    (void)rexp_report_unsupported_once("nccl");
    rexp_gate_wait_if_needed("ncclCommInitAll");
    REXP_RESOLVE_OR_FAIL(s_fn, rexp_nccl_init_all_fn, "ncclCommInitAll");
    return _f(comm, ndev, devlist);
}

/* --------------------------------------------------------------------------
 * Compile-time read-only .text static trampoline table (x86_64 SysV ABI)
 * -------------------------------------------------------------------------- */

#if defined(__x86_64__)

#define REXP_FOR_16(M, pfx) \
    M(pfx##0) M(pfx##1) M(pfx##2) M(pfx##3) \
    M(pfx##4) M(pfx##5) M(pfx##6) M(pfx##7) \
    M(pfx##8) M(pfx##9) M(pfx##a) M(pfx##b) \
    M(pfx##c) M(pfx##d) M(pfx##e) M(pfx##f)

#define REXP_FOR_256(M, pfx) \
    REXP_FOR_16(M, pfx##0) REXP_FOR_16(M, pfx##1) \
    REXP_FOR_16(M, pfx##2) REXP_FOR_16(M, pfx##3) \
    REXP_FOR_16(M, pfx##4) REXP_FOR_16(M, pfx##5) \
    REXP_FOR_16(M, pfx##6) REXP_FOR_16(M, pfx##7) \
    REXP_FOR_16(M, pfx##8) REXP_FOR_16(M, pfx##9) \
    REXP_FOR_16(M, pfx##a) REXP_FOR_16(M, pfx##b) \
    REXP_FOR_16(M, pfx##c) REXP_FOR_16(M, pfx##d) \
    REXP_FOR_16(M, pfx##e) REXP_FOR_16(M, pfx##f)

#define REXP_EMIT_STUB(id) \
    ".p2align 4\n" \
    ".Lrexp_stub_" #id ":\n" \
    "endbr64\n" \
    "movq g_rexp_state(%rip), %r10\n" \
    "testq %r10, %r10\n" \
    "jz 1f\n" \
    "cmpb $0, (%r10)\n" \
    "jne 2f\n" \
    "1:\n" \
    "leaq g_rexp_slots(%rip), %r11\n" \
    "jmp *(" #id " * 8)(%r11)\n" \
    "2:\n" \
    "movl $" #id ", %r10d\n" \
    "jmp .Lrexp_stub_slow_common\n"

#define REXP_EMIT_UNSUP_STUB(id) \
    ".p2align 4\n" \
    ".Lrexp_unsup_stub_" #id ":\n" \
    "endbr64\n" \
    "leaq g_rexp_unsup_fired(%rip), %r10\n" \
    "cmpb $0, " #id "(%r10)\n" \
    "je 2f\n" \
    "movq g_rexp_state(%rip), %r10\n" \
    "testq %r10, %r10\n" \
    "jz 1f\n" \
    "cmpb $0, (%r10)\n" \
    "jne 2f\n" \
    "1:\n" \
    "leaq g_rexp_slots(%rip), %r11\n" \
    "jmp *((2048 + " #id ") * 8)(%r11)\n" \
    "2:\n" \
    "movl $(2048 + " #id "), %r10d\n" \
    "jmp .Lrexp_stub_slow_common\n"

#define REXP_EMIT_STUB_PTR(id)       ".quad .Lrexp_stub_" #id "\n"
#define REXP_EMIT_UNSUP_STUB_PTR(id) ".quad .Lrexp_unsup_stub_" #id "\n"

__asm__(
    ".section .text\n"
    ".p2align 4\n"
    ".globl g_rexp_stubs_start\n"
    ".hidden g_rexp_stubs_start\n"
    "g_rexp_stubs_start:\n"
    ".Lrexp_stub_slow_common:\n"
    /* On entry: %rsp == 16n + 8 (call return addr), %r10d == slot_idx.
     * Subtract 200 bytes (12*16 + 8) -> %rsp == 16m (16-byte aligned for movaps & call). */
    "subq $200, %rsp\n"
    "movups %xmm0, 0(%rsp)\n"
    "movups %xmm1, 16(%rsp)\n"
    "movups %xmm2, 32(%rsp)\n"
    "movups %xmm3, 48(%rsp)\n"
    "movups %xmm4, 64(%rsp)\n"
    "movups %xmm5, 80(%rsp)\n"
    "movups %xmm6, 96(%rsp)\n"
    "movups %xmm7, 112(%rsp)\n"
    "movq %rax, 128(%rsp)\n"
    "movq %rdi, 136(%rsp)\n"
    "movq %rsi, 144(%rsp)\n"
    "movq %rdx, 152(%rsp)\n"
    "movq %rcx, 160(%rsp)\n"
    "movq %r8,  168(%rsp)\n"
    "movq %r9,  176(%rsp)\n"
    "movq %r10, 184(%rsp)\n"
    "movl %r10d, %edi\n"
    "call rexp_gate_slow_acquire\n"
    "movq 184(%rsp), %r10\n"
    "movq 176(%rsp), %r9\n"
    "movq 168(%rsp), %r8\n"
    "movq 160(%rsp), %rcx\n"
    "movq 152(%rsp), %rdx\n"
    "movq 144(%rsp), %rsi\n"
    "movq 136(%rsp), %rdi\n"
    "movq 128(%rsp), %rax\n"
    "movups 112(%rsp), %xmm7\n"
    "movups 96(%rsp),  %xmm6\n"
    "movups 80(%rsp),  %xmm5\n"
    "movups 64(%rsp),  %xmm4\n"
    "movups 48(%rsp),  %xmm3\n"
    "movups 32(%rsp),  %xmm2\n"
    "movups 16(%rsp),  %xmm1\n"
    "movups 0(%rsp),   %xmm0\n"
    "addq $200, %rsp\n"
    "leaq g_rexp_slots(%rip), %r11\n"
    "jmp *(%r11,%r10,8)\n"
    REXP_FOR_256(REXP_EMIT_STUB, 0x0)
    REXP_FOR_256(REXP_EMIT_STUB, 0x1)
    REXP_FOR_256(REXP_EMIT_STUB, 0x2)
    REXP_FOR_256(REXP_EMIT_STUB, 0x3)
    REXP_FOR_256(REXP_EMIT_STUB, 0x4)
    REXP_FOR_256(REXP_EMIT_STUB, 0x5)
    REXP_FOR_256(REXP_EMIT_STUB, 0x6)
    REXP_FOR_256(REXP_EMIT_STUB, 0x7)
    REXP_FOR_16(REXP_EMIT_UNSUP_STUB, 0x0)
    REXP_FOR_16(REXP_EMIT_UNSUP_STUB, 0x1)
    REXP_FOR_16(REXP_EMIT_UNSUP_STUB, 0x2)
    REXP_FOR_16(REXP_EMIT_UNSUP_STUB, 0x3)
    ".globl g_rexp_stubs_end\n"
    ".hidden g_rexp_stubs_end\n"
    "g_rexp_stubs_end:\n"
);

__asm__(
    ".section .data.rel.ro,\"aw\",@progbits\n"
    ".p2align 3\n"
    ".globl g_rexp_stub_table\n"
    ".hidden g_rexp_stub_table\n"
    "g_rexp_stub_table:\n"
    REXP_FOR_256(REXP_EMIT_STUB_PTR, 0x0)
    REXP_FOR_256(REXP_EMIT_STUB_PTR, 0x1)
    REXP_FOR_256(REXP_EMIT_STUB_PTR, 0x2)
    REXP_FOR_256(REXP_EMIT_STUB_PTR, 0x3)
    REXP_FOR_256(REXP_EMIT_STUB_PTR, 0x4)
    REXP_FOR_256(REXP_EMIT_STUB_PTR, 0x5)
    REXP_FOR_256(REXP_EMIT_STUB_PTR, 0x6)
    REXP_FOR_256(REXP_EMIT_STUB_PTR, 0x7)
    ".globl g_rexp_unsup_stub_table\n"
    ".hidden g_rexp_unsup_stub_table\n"
    "g_rexp_unsup_stub_table:\n"
    REXP_FOR_16(REXP_EMIT_UNSUP_STUB_PTR, 0x0)
    REXP_FOR_16(REXP_EMIT_UNSUP_STUB_PTR, 0x1)
    REXP_FOR_16(REXP_EMIT_UNSUP_STUB_PTR, 0x2)
    REXP_FOR_16(REXP_EMIT_UNSUP_STUB_PTR, 0x3)
    ".section .text\n"
);

#endif /* __x86_64__ */
