#!/usr/bin/env bash
# Slurm Epilog hook for REXP event-driven transparent GPU borrowing.
# Cleans up owner registration on completed Slurm GPUs so frozen/queued
# borrow jobs can immediately resume or start.

set -u

SOCK="${REXP_PREEMPT_CONTROL_SOCK:-/run/rexp-preempt/control.sock}"
REXP_BIN="${REXP_BIN:-$(command -v rexp 2>/dev/null || echo /usr/local/bin/rexp)}"

[ -S "$SOCK" ] || exit 0
[ -x "$REXP_BIN" ] || exit 0

RAW_GPUS="${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"
GPU_LIST=()
if [ -n "$RAW_GPUS" ] && [ "$RAW_GPUS" != "NoDevFiles" ]; then
    IFS=',' read -r -a GPU_ARR <<< "$RAW_GPUS"
    for g in "${GPU_ARR[@]}"; do
        GPU_IDX="${g// /}"
        case "$GPU_IDX" in
            ''|*[!0-9]*) continue ;;
        esac
        GPU_LIST+=("$GPU_IDX")
    done
fi

if [ "${#GPU_LIST[@]}" -gt 0 ]; then
    for GPU_IDX in "${GPU_LIST[@]}"; do
        if [ -n "${SLURM_JOB_ID:-}" ]; then
            "$REXP_BIN" preempt release \
                --gpu "$GPU_IDX" \
                --job-id "$SLURM_JOB_ID" \
                --trigger slurm_epilog \
                --socket "$SOCK" \
                --json >/dev/null 2>&1 || true
        else
            "$REXP_BIN" preempt release \
                --gpu "$GPU_IDX" \
                --trigger slurm_epilog \
                --socket "$SOCK" \
                --json >/dev/null 2>&1 || true
        fi
    done
elif [ -n "${SLURM_JOB_ID:-}" ]; then
    # Fallback when SLURM_JOB_GPUS is missing, NoDevFiles, or UUID-formatted (e.g. GPU-xxxx-...)
    "$REXP_BIN" preempt release-by-job-id \
        --job-id "$SLURM_JOB_ID" \
        --trigger slurm_epilog \
        --socket "$SOCK" \
        --json >/dev/null 2>&1
    REL_RC=$?
    if [ "$REL_RC" -eq 2 ]; then
        PY_BIN="${REXP_PYTHON_BIN:-$(command -v python3 2>/dev/null || echo /usr/bin/python3)}"
        if [ -x "$PY_BIN" ]; then
            "$PY_BIN" -m rexp.preempt.standalone_cli release-by-job-id \
                --job-id "$SLURM_JOB_ID" \
                --trigger slurm_epilog \
                --socket "$SOCK" \
                --json >/dev/null 2>&1 || true
        fi
    fi
fi
exit 0
