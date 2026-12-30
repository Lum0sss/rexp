#!/usr/bin/env bash
# Slurm TaskProlog hook (runs as unprivileged job user; ZERO control.sock access needed).
# Verifies single-node single-GPU allocation + daemon-created regular non-symlink shm file,
# then safely emits export lines appending librexp_gpu_gate.so to LD_PRELOAD and
# ,expandable_segments:False to both PYTORCH_CUDA_ALLOC_CONF and PYTORCH_ALLOC_CONF.

set -u

RUNTIME_DIR="${REXP_PREEMPT_RUNTIME_DIR:-/run/rexp-preempt}"
SHM_DIR="${REXP_PREEMPT_SHM_DIR:-${RUNTIME_DIR}/shm}"
GATE_SOCK="${REXP_PREEMPT_GATE_SOCK:-${RUNTIME_DIR}/gate.sock}"

# Security invariant: NEVER trust unprivileged job environment `REXP_GATE_LIB`.
# Read optional override strictly from root-owned, non-group/world-writable `/etc/rexp/preempt.env`.
GATE_LIB="/usr/local/lib/rexp/librexp_gpu_gate.so"
PREEMPT_ENV_FILE="/etc/rexp/preempt.env"
if [ -f "$PREEMPT_ENV_FILE" ] && [ ! -L "$PREEMPT_ENV_FILE" ]; then
    ENV_META="$(stat -Lc '%u %a' "$PREEMPT_ENV_FILE" 2>/dev/null || true)"
    ENV_UID="${ENV_META%% *}"
    ENV_MODE="${ENV_META#* }"
    if [ "$ENV_UID" = "0" ] && [ -n "$ENV_MODE" ]; then
        case "$ENV_MODE" in
            ''|*[!0-7]*) ;;
            *)
                if [ "$(( 8#${ENV_MODE} & 022 ))" -eq 0 ]; then
                    while IFS='=' read -r raw_k raw_v || [ -n "$raw_k" ]; do
                        raw_k="${raw_k#"${raw_k%%[![:space:]]*}"}"
                        raw_k="${raw_k%"${raw_k##*[![:space:]]}"}"
                        if [ "$raw_k" = "REXP_GATE_LIB" ]; then
                            raw_v="${raw_v#"${raw_v%%[![:space:]]*}"}"
                            raw_v="${raw_v%"${raw_v##*[![:space:]]}"}"
                            raw_v="${raw_v#\"}"
                            raw_v="${raw_v%\"}"
                            raw_v="${raw_v#\'}"
                            raw_v="${raw_v%\'}"
                            if [ -n "$raw_v" ]; then
                                GATE_LIB="$raw_v"
                            fi
                        fi
                    done < "$PREEMPT_ENV_FILE"
                fi
                ;;
        esac
    fi
fi

NNODES="${SLURM_NNODES:-1}"
if [ "$NNODES" != "1" ]; then
    exit 0
fi

JOB_ID="${SLURM_JOB_ID:-}"
case "$JOB_ID" in
    ''|*[!A-Za-z0-9_.-]*) exit 0 ;;
esac

# Root Prolog already enforced SLURM_JOB_GPUS single-GPU eligibility by creating
# job_<id>_gpu<g>.shm ONLY for single-GPU single-node jobs. On `srun` steps Slurm 26.11
# exports SLURM_STEP_GPUS (rather than SLURM_JOB_GPUS), so fall back cleanly while still
# gating strictly on the root-authorized regular shm file.
RAW_GPUS="${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-}}"
case "$RAW_GPUS" in
    ''|*[!0-9]*) exit 0 ;;
esac
GPU_IDX="$RAW_GPUS"

SHM_PATH="${SHM_DIR}/job_${JOB_ID}_gpu${GPU_IDX}.shm"

# Strict existence & non-symlink checks (zero control.sock interaction)
[ -f "$SHM_PATH" ] && [ ! -L "$SHM_PATH" ] || exit 0
[ -S "$GATE_SOCK" ] && [ ! -L "$GATE_SOCK" ] || exit 0
[ -f "$GATE_LIB" ] && [ ! -L "$GATE_LIB" ] || exit 0

# Reject whitespace or control characters in paths before emitting exports
case "${SHM_PATH}${GATE_SOCK}${GATE_LIB}" in
    *$'\n'*|*$'\r'*|*[[:space:]]*) exit 0 ;;
esac

# Append librexp_gpu_gate.so to the END of existing LD_PRELOAD (preserves RTLD_NEXT for earlier shims)
PREV_PRELOAD="${LD_PRELOAD:-}"
case "$PREV_PRELOAD" in
    *$'\n'*|*$'\r'*) PREV_PRELOAD="" ;;
esac
if [ -n "$PREV_PRELOAD" ]; then
    case ":${PREV_PRELOAD}:" in
        *":${GATE_LIB}:"*) NEW_PRELOAD="$PREV_PRELOAD" ;;
        *) NEW_PRELOAD="${PREV_PRELOAD}:${GATE_LIB}" ;;
    esac
else
    NEW_PRELOAD="$GATE_LIB"
fi

append_alloc_conf() {
    local prev="$1"
    case "$prev" in
        *$'\n'*|*$'\r'*) prev="" ;;
    esac
    if [ -z "$prev" ]; then
        printf '%s' "expandable_segments:False"
    else
        case ",${prev}," in
            *",expandable_segments:False,"*) printf '%s' "$prev" ;;
            *) printf '%s' "${prev},expandable_segments:False" ;;
        esac
    fi
}

NEW_CUDA_ALLOC="$(append_alloc_conf "${PYTORCH_CUDA_ALLOC_CONF:-}")"
NEW_PYTORCH_ALLOC="$(append_alloc_conf "${PYTORCH_ALLOC_CONF:-}")"

printf 'export REXP_GATE_SHM=%s\n' "$SHM_PATH"
printf 'export REXP_GATE_SOCK=%s\n' "$GATE_SOCK"
printf 'export PYTORCH_CUDA_ALLOC_CONF=%s\n' "$NEW_CUDA_ALLOC"
printf 'export PYTORCH_ALLOC_CONF=%s\n' "$NEW_PYTORCH_ALLOC"
# Skip host-side LD_PRELOAD inside Pyxis/Enroot containers where host GATE_LIB may not exist or match container glibc
if [ -z "${PYXIS_CONTAINER_IMAGE:-}" ] \
    && [ -z "${SLURM_SPANK__SLURM_SPANK_OPTION_pyxis_container_image:-}" ] \
    && [ -z "${ENROOT_ROOTFS:-}" ]; then
    printf 'export LD_PRELOAD=%s\n' "$NEW_PRELOAD"
fi
exit 0
