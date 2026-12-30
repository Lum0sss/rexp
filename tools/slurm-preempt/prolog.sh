#!/usr/bin/env bash
# Slurm Prolog hook (runs as root) for REXP event-driven transparent GPU borrowing.
# 1. Authoritatively parses SLURM_JOB_GPUS (never prefers SLURM_STEP_GPUS).
# 2. Synchronously reclaims every allocated GPU (FAIL-CLOSED exit 1 if daemon is running and reclaim fails).
# 3. Registers owner with rexp-preemptd for every allocated GPU:
#    - Single-GPU single-node non-container (N == 1 && NNODES == 1): creates 0644 gate shm file.
#    - Multi-GPU, multi-node, or Pyxis/Enroot container (`container=1` in Slurm job comment):
#      reserves GPUs with --reserved-only (lending_eligible=False) so no borrower can start
#      or resume on those GPUs until Epilog releases them.

set -u

SOCK="${REXP_PREEMPT_CONTROL_SOCK:-/run/rexp-preempt/control.sock}"
REXP_BIN="${REXP_BIN:-$(command -v rexp 2>/dev/null || echo /usr/local/bin/rexp)}"

_cleanup_orphan_borrow_scopes() {
    if command -v systemctl >/dev/null 2>&1; then
        ORPHAN_UNITS="$(systemctl list-units --plain --no-legend 'rexp-borrow-*.scope' 2>/dev/null | awk '{print $1}')"
        if [ -n "$ORPHAN_UNITS" ]; then
            while IFS= read -r unit; do
                [ -n "$unit" ] || continue
                echo "[rexp-preempt prolog] WARNING: daemon unreachable; killing orphaned borrower scope ${unit}" >&2
                systemctl kill --signal=SIGKILL "$unit" >/dev/null 2>&1 || true
                systemctl stop --no-block "$unit" >/dev/null 2>&1 || true
            done <<< "$ORPHAN_UNITS"
        fi
    fi
}

if [ ! -S "$SOCK" ]; then
    _cleanup_orphan_borrow_scopes
    exit 0
fi
[ -x "$REXP_BIN" ] || exit 0

RAW_GPUS="${SLURM_JOB_GPUS:-}"
[ -n "$RAW_GPUS" ] || exit 0
[ "$RAW_GPUS" = "NoDevFiles" ] && exit 0

GPU_LIST=()
IFS=',' read -r -a RAW_ARR <<< "$RAW_GPUS"
for g in "${RAW_ARR[@]}"; do
    GPU_IDX="${g// /}"
    case "$GPU_IDX" in
        ''|*[!0-9]*) continue ;;
    esac
    GPU_LIST+=("$GPU_IDX")
done

GPU_COUNT="${#GPU_LIST[@]}"
[ "$GPU_COUNT" -gt 0 ] || exit 0

NNODES="${SLURM_NNODES:-1}"
case "$NNODES" in
    ''|*[!0-9]*) NNODES=1 ;;
esac

JOB_ID="${SLURM_JOB_ID:-unknown}"
JOB_UID="${SLURM_JOB_UID:-0}"
case "$JOB_UID" in
    ''|*[!0-9]*) JOB_UID=0 ;;
esac

REASON="slurm_prolog:job_${JOB_ID}"
RECLAIM_TIMEOUT="${REXP_PREEMPT_RECLAIM_TIMEOUT:-65}"
case "$RECLAIM_TIMEOUT" in
    ''|*[!0-9.]*) RECLAIM_TIMEOUT=65 ;;
esac

# Detect Pyxis/Enroot container jobs tagged with `:container=1` in Slurm `--comment`
# and force `--reserved-only` so host-side CUDA gate lending never collides with containers.
RESERVED_ONLY_ARGS=()
if [ -n "${SLURM_JOB_ID:-}" ] && command -v scontrol >/dev/null 2>&1; then
    JOB_DESC="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null || true)"
    JOB_COMMENT="$(printf '%s\n' "$JOB_DESC" | sed -n 's/.*Comment=\([^[:space:]]*\).*/\1/p' | head -n 1)"
    case ":${JOB_COMMENT}:" in
        *":container=1:"*|*";container=1:"*|*",container=1:"*|*":container=1;"*|*":container=1,"*)
            RESERVED_ONLY_ARGS+=(--reserved-only)
            ;;
    esac
fi

_rollback_registered_gpus() {
    if [ "${#REGISTERED_GPUS[@]}" -gt 0 ]; then
        for REG_GPU in "${REGISTERED_GPUS[@]}"; do
            "$REXP_BIN" preempt release \
                --gpu "$REG_GPU" \
                --job-id "$SLURM_JOB_ID" \
                --trigger slurm_prolog \
                --timeout 10 \
                --socket "$SOCK" \
                --json >/dev/null 2>&1 || true
        done
    fi
}

# Prefer atomic `prolog-claim` directly (eliminates extra Python startup from `--help`);
# fall back to legacy reclaim + register-owner ONLY when CLI exits 2 (unknown subcommand/option).
if [ -n "${SLURM_JOB_ID:-}" ]; then
    GPU_CSV="$(IFS=,; printf '%s' "${GPU_LIST[*]}")"
    CLAIM_OUT="$("$REXP_BIN" preempt prolog-claim \
        --job-id "$SLURM_JOB_ID" \
        --gpus "$GPU_CSV" \
        --uid "$JOB_UID" \
        --gpu-count "$GPU_COUNT" \
        --nnodes "$NNODES" \
        --reason "$REASON" \
        --trigger slurm_prolog \
        --timeout "$RECLAIM_TIMEOUT" \
        --socket "$SOCK" \
        --json \
        "${RESERVED_ONLY_ARGS[@]}" 2>&1)"
    CLAIM_RC=$?
    if [ "$CLAIM_RC" -eq 0 ]; then
        exit 0
    elif [ "$CLAIM_RC" -ne 2 ]; then
        case "$CLAIM_OUT" in
            *'"TIMEOUT_ERROR"'*)
                echo "[rexp-preempt prolog] ERROR: prolog-claim timed out for GPUs ${GPU_CSV} (job ${SLURM_JOB_ID}); failing closed: ${CLAIM_OUT}" >&2
                exit 1
                ;;
            *'"TRANSPORT_ERROR"'*)
                echo "[rexp-preempt prolog] WARNING: stale socket (${SOCK}); cleaning orphan scopes and failing open" >&2
                _cleanup_orphan_borrow_scopes
                exit 0
                ;;
            *)
                echo "[rexp-preempt prolog] ERROR: prolog-claim failed for GPUs ${GPU_CSV} (job ${SLURM_JOB_ID}): ${CLAIM_OUT}" >&2
                exit 1
                ;;
        esac
    fi
fi

for GPU_IDX in "${GPU_LIST[@]}"; do
    RECLAIM_OUT="$("$REXP_BIN" preempt reclaim \
        --gpu "$GPU_IDX" \
        --reason "$REASON" \
        --trigger slurm_prolog \
        --timeout "$RECLAIM_TIMEOUT" \
        --socket "$SOCK" \
        --json 2>&1)"
    RECLAIM_RC=$?
    if [ "$RECLAIM_RC" -ne 0 ]; then
        case "$RECLAIM_OUT" in
            *'"TIMEOUT_ERROR"'*)
                echo "[rexp-preempt prolog] ERROR: reclaim timed out for GPU ${GPU_IDX} (job ${JOB_ID}); failing closed without killing live borrowers: ${RECLAIM_OUT}" >&2
                exit 1
                ;;
            *'"TRANSPORT_ERROR"'*)
                echo "[rexp-preempt prolog] WARNING: stale socket (${SOCK}); cleaning orphan scopes and failing open" >&2
                _cleanup_orphan_borrow_scopes
                exit 0
                ;;
            *)
                echo "[rexp-preempt prolog] ERROR: failed to reclaim GPU ${GPU_IDX} for job ${JOB_ID}: ${RECLAIM_OUT}" >&2
                exit 1
                ;;
        esac
    fi
done

if [ -n "${SLURM_JOB_ID:-}" ]; then
    REGISTERED_GPUS=()
    for GPU_IDX in "${GPU_LIST[@]}"; do
        REG_OUT="$("$REXP_BIN" preempt register-owner \
            --job-id "$SLURM_JOB_ID" \
            --gpu "$GPU_IDX" \
            --uid "$JOB_UID" \
            --gpu-count "$GPU_COUNT" \
            --nnodes "$NNODES" \
            --timeout "$RECLAIM_TIMEOUT" \
            --socket "$SOCK" \
            --json \
            "${RESERVED_ONLY_ARGS[@]}" 2>&1)"
        REG_RC=$?
        if [ "$REG_RC" -ne 0 ]; then
            case "$REG_OUT" in
                *'"TIMEOUT_ERROR"'*)
                    echo "[rexp-preempt prolog] ERROR: register-owner timed out on GPU ${GPU_IDX} for job ${SLURM_JOB_ID}; rolling back and failing closed: ${REG_OUT}" >&2
                    _rollback_registered_gpus
                    exit 1
                    ;;
                *'"TRANSPORT_ERROR"'*)
                    echo "[rexp-preempt prolog] WARNING: daemon vanished during register-owner; cleaning orphan scopes and failing open" >&2
                    _cleanup_orphan_borrow_scopes
                    exit 0
                    ;;
                *)
                    echo "[rexp-preempt prolog] ERROR: failed to register owner GPU ${GPU_IDX} for job ${SLURM_JOB_ID}; rolling back registered GPUs: ${REG_OUT}" >&2
                    _rollback_registered_gpus
                    exit 1
                    ;;
            esac
        fi
        REGISTERED_GPUS+=("$GPU_IDX")
    done
fi

exit 0
