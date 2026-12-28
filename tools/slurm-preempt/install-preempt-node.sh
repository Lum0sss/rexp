#!/usr/bin/env bash
# Idempotent installer and rollback script for REXP event-driven GPU preemption on a Slurm compute node.
# Zero Slurm C patches required.
#
# Usage:
#   sudo bash install-preempt-node.sh \
#       --gate-lib /path/to/librexp_gpu_gate-linux-x86_64.so \
#       [--gate-sha256 <expected_sha256>] \
#       [--hook-dir /usr/local/lib/rexp] \
#       [--enabled-gpus 0,1,2,3] \
#       [--excluded-gpus 5] \
#       [--borrow-user <posix_user>]
#   sudo bash install-preempt-node.sh --uninstall

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOOK_DIR=""
SLURM_CONF="${SLURM_CONF:-/etc/slurm/slurm.conf}"
REXP_BIN="${REXP_BIN:-$(command -v rexp 2>/dev/null || echo /usr/local/bin/rexp)}"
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
        --hook-dir) HOOK_DIR="$2"; shift 2 ;;
        --gate-lib) GATE_SRC="$2"; shift 2 ;;
        --gate-sha256) GATE_SHA256="$2"; shift 2 ;;
        --enabled-gpus) ENABLED_GPUS="$2"; shift 2 ;;
        --excluded-gpus) EXCLUDED_GPUS="$2"; shift 2 ;;
        --borrow-user) BORROW_USER="$2"; shift 2 ;;
        --cuda-checkpoint-bin) CUDA_CKPT_BIN="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [ -z "$HOOK_DIR" ] && [ -f "$SLURM_CONF" ]; then
    EXISTING_PROLOG="$(awk -F= '/^[[:space:]]*Prolog[[:space:]]*=/{val=$2; sub(/#.*/, "", val); gsub(/^[[:space:]]+|[[:space:]]+$/, "", val); print val; exit}' "$SLURM_CONF" 2>/dev/null || true)"
    if [ -n "$EXISTING_PROLOG" ]; then
        CAND_DIR="$(dirname "$EXISTING_PROLOG")"
        if [ -n "$CAND_DIR" ] && [ "$CAND_DIR" != "." ] && [ "$CAND_DIR" != "/" ]; then
            HOOK_DIR="$CAND_DIR"
        fi
    fi
fi
if [ -z "$HOOK_DIR" ]; then
    HOOK_DIR="/etc/slurm/rexp-preempt"
fi

if [ "$(id -u)" -ne 0 ]; then
    echo "ERROR: must run as root" >&2
    exit 1
fi

if [ "$UNINSTALL" -eq 1 ]; then
    systemctl disable --now rexp-preemptd.service 2>/dev/null || true
    rm -f "$UNIT_DST"
    rm -f "$HOOK_DIR/task_prolog.sh" "$HOOK_DIR/prolog.sh" "$HOOK_DIR/epilog.sh"
    rmdir "$HOOK_DIR" 2>/dev/null || true
    systemctl daemon-reload
    echo "Uninstalled rexp-preemptd service and Slurm hooks from ${HOOK_DIR}."
    echo "Remember to remove Prolog/Epilog/TaskProlog entries from ${SLURM_CONF} and run: scontrol reconfigure"
    exit 0
fi

# 0. Verify installed `rexp` CLI supports updated hook options BEFORE touching hooks
if [ ! -x "$REXP_BIN" ]; then
    echo "ERROR: rexp CLI not found or not executable at ${REXP_BIN}. Upgrade/install the rexp wheel first." >&2
    exit 1
fi
RELEASE_HELP="$(NO_COLOR=1 CLICOLOR=0 TERM=dumb "$REXP_BIN" preempt release --help 2>&1 || true)"
REG_HELP="$(NO_COLOR=1 CLICOLOR=0 TERM=dumb "$REXP_BIN" preempt register-owner --help 2>&1 || true)"
if ! printf '%s' "$RELEASE_HELP" | grep -q -- '--trigger'; then
    echo "ERROR: ${REXP_BIN} is outdated (missing 'rexp preempt release --trigger'). Upgrade the rexp wheel first before installing Slurm hooks." >&2
    exit 1
fi
if ! printf '%s' "$REG_HELP" | grep -q -- '--timeout'; then
    echo "ERROR: ${REXP_BIN} is outdated (missing 'rexp preempt register-owner --timeout'). Upgrade the rexp wheel first before installing Slurm hooks." >&2
    exit 1
fi

_install_hook_atomic() {
    local src="$1"
    local dst="$2"
    local tmp_file
    tmp_file="$(mktemp "${dst}.tmp.XXXXXX")"
    cp "$src" "$tmp_file"
    chmod 0755 "$tmp_file"
    mv -f "$tmp_file" "$dst"
}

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
    "$REXP_BIN" preempt build-gate --out "$GATE_DST"
fi

# 2. Install Slurm hook scripts atomically in target hook directory
mkdir -p "$HOOK_DIR"
_install_hook_atomic "$SCRIPT_DIR/task_prolog.sh" "$HOOK_DIR/task_prolog.sh"
_install_hook_atomic "$SCRIPT_DIR/prolog.sh" "$HOOK_DIR/prolog.sh"
_install_hook_atomic "$SCRIPT_DIR/epilog.sh" "$HOOK_DIR/epilog.sh"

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
