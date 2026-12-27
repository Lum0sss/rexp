#!/usr/bin/env bash
# Idempotent installer and rollback script for REXP event-driven GPU preemption on a Slurm compute node.
# Zero Slurm C patches required.
#
# Usage:
#   sudo bash install-preempt-node.sh \
#       --gate-lib /path/to/librexp_gpu_gate-linux-x86_64.so \
#       [--gate-sha256 <expected_sha256>] \
#       [--enabled-gpus 0,1,2,3] \
#       [--excluded-gpus 5] \
#       [--borrow-user <posix_user>]
#   sudo bash install-preempt-node.sh --uninstall

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOOK_DIR="/etc/slurm/rexp-preempt"
GATE_DST="/usr/local/lib/rexp/librexp_gpu_gate.so"
CONF_DIR="/etc/rexp"
CONF_FILE="${CONF_DIR}/preempt.yaml"
UNIT_DST="/etc/systemd/system/rexp-preemptd.service"

UNINSTALL=0
GATE_SRC=""
GATE_SHA256=""
ENABLED_GPUS=""
EXCLUDED_GPUS=""
BORROW_USER=""
CUDA_CKPT_BIN="/usr/local/bin/cuda-checkpoint"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --uninstall) UNINSTALL=1; shift ;;
        --gate-lib) GATE_SRC="$2"; shift 2 ;;
        --gate-sha256) GATE_SHA256="$2"; shift 2 ;;
        --enabled-gpus) ENABLED_GPUS="$2"; shift 2 ;;
        --excluded-gpus) EXCLUDED_GPUS="$2"; shift 2 ;;
        --borrow-user) BORROW_USER="$2"; shift 2 ;;
        --cuda-checkpoint-bin) CUDA_CKPT_BIN="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [ "$(id -u)" -ne 0 ]; then
    echo "ERROR: must run as root" >&2
    exit 1
fi

if [ "$UNINSTALL" -eq 1 ]; then
    systemctl disable --now rexp-preemptd.service 2>/dev/null || true
    rm -f "$UNIT_DST"
    rm -rf "$HOOK_DIR"
    systemctl daemon-reload
    echo "Uninstalled rexp-preemptd service and Slurm hooks."
    echo "Remember to remove Prolog/Epilog/TaskProlog entries from /etc/slurm/slurm.conf and run: scontrol reconfigure"
    exit 0
fi

# 1. Install librexp_gpu_gate.so (prefer verified CI artifact; optional build-gate fallback)
mkdir -p "$(dirname "$GATE_DST")"
if [ -n "$GATE_SRC" ]; then
    if [ ! -f "$GATE_SRC" ]; then
        echo "ERROR: gate library not found: $GATE_SRC" >&2
        exit 1
    fi
    if [ -n "$GATE_SHA256" ]; then
        ACTUAL_SHA="$(sha256sum "$GATE_SRC" | awk '{print $1}')"
        if [ "$ACTUAL_SHA" != "$GATE_SHA256" ]; then
            echo "ERROR: SHA-256 mismatch for $GATE_SRC (expected $GATE_SHA256, got $ACTUAL_SHA)" >&2
            exit 1
        fi
    fi
    install -m 0755 "$GATE_SRC" "$GATE_DST"
elif [ ! -f "$GATE_DST" ]; then
    rexp preempt build-gate --out "$GATE_DST"
fi

# 2. Install Slurm hook scripts
mkdir -p "$HOOK_DIR"
install -m 0755 "$SCRIPT_DIR/task_prolog.sh" "$HOOK_DIR/task_prolog.sh"
install -m 0755 "$SCRIPT_DIR/prolog.sh" "$HOOK_DIR/prolog.sh"
install -m 0755 "$SCRIPT_DIR/epilog.sh" "$HOOK_DIR/epilog.sh"

# 3. Generate /etc/rexp/preempt.yaml if absent
mkdir -p "$CONF_DIR" /run/rexp-preempt /var/lib/rexp-preempt /var/log/rexp-preempt
if [ ! -f "$CONF_FILE" ]; then
    {
        echo "# REXP Event-Driven Transparent GPU Borrowing Configuration"
        if [ -n "$ENABLED_GPUS" ]; then
            echo "enabled_gpus: [${ENABLED_GPUS}]"
        fi
        if [ -n "$EXCLUDED_GPUS" ]; then
            echo "excluded_gpus: [${EXCLUDED_GPUS}]"
        fi
        echo "min_idle_s: 60.0"
        echo "reclaim_cooldown_s: 30.0"
        echo "mem_reserve_mib: 8192"
        echo "mem_multiplier: 1.5"
        echo "cuda_checkpoint_bin: ${CUDA_CKPT_BIN}"
        echo "gate_lib_path: ${GATE_DST}"
        echo "runtime_dir: /run/rexp-preempt"
        echo "state_db_path: /var/lib/rexp-preempt/state.db"
        echo "borrow_log_dir: /var/log/rexp-preempt"
        echo "use_systemd_scope: true"
        if [ -n "$BORROW_USER" ]; then
            echo "default_borrow_user: \"${BORROW_USER}\""
        fi
    } > "$CONF_FILE"
    chmod 0644 "$CONF_FILE"
fi

# 4. Install and enable systemd service
install -m 0644 "$SCRIPT_DIR/rexp-preemptd.service" "$UNIT_DST"
systemctl daemon-reload
systemctl enable --now rexp-preemptd.service

echo "Installed rexp-preemptd successfully."
echo "Add the following lines to /etc/slurm/slurm.conf (after backing up slurm.conf) and run 'scontrol reconfigure':"
echo "  Prolog=${HOOK_DIR}/prolog.sh"
echo "  Epilog=${HOOK_DIR}/epilog.sh"
echo "  TaskProlog=${HOOK_DIR}/task_prolog.sh"
