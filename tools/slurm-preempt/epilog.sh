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
[ -n "$RAW_GPUS" ] || exit 0
[ "$RAW_GPUS" = "NoDevFiles" ] && exit 0

IFS=',' read -r -a GPU_ARR <<< "$RAW_GPUS"
for g in "${GPU_ARR[@]}"; do
    GPU_IDX="${g// /}"
    case "$GPU_IDX" in
        ''|*[!0-9]*) continue ;;
    esac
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
exit 0
