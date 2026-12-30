#!/usr/bin/env bash
# Idempotent installer and rollback script for REXP event-driven GPU preemption on a Slurm compute node.
# Zero Slurm C patches required.
#
# Usage:
#   sudo bash install-preempt-node.sh \
#       --gate-lib /path/to/librexp_gpu_gate-linux-x86_64.so \
#       [--gate-sha256 <expected_sha256>] \
#       [--hook-dir /etc/slurm/rexp-preempt] \
#       [--enabled-gpus 0,1,2,3] \
#       [--excluded-gpus 5] \
#       [--borrow-user <posix_user>]
#   sudo bash install-preempt-node.sh --uninstall [--hook-dir /etc/slurm/rexp-preempt]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOOK_DIR="/etc/slurm/rexp-preempt"
REXP_HOOK_MARKER="# REXP-PREEMPT-HOOK"
SLURM_CONF="${SLURM_CONF:-/etc/slurm/slurm.conf}"
REXP_BIN="${REXP_BIN:-$(command -v rexp 2>/dev/null || echo /usr/local/bin/rexp)}"
GATE_DST="${GATE_DST:-/usr/local/lib/rexp/librexp_gpu_gate.so}"
CONF_DIR="${CONF_DIR:-/etc/rexp}"
CONF_FILE="${CONF_DIR}/preempt.yaml"
PREEMPT_ENV_FILE="${PREEMPT_ENV_FILE:-/etc/rexp/preempt.env}"
UNIT_DST="${UNIT_DST:-/etc/systemd/system/rexp-preemptd.service}"
RUNTIME_DIR="${RUNTIME_DIR:-/run/rexp-preempt}"
STATE_DIR="${STATE_DIR:-/var/lib/rexp-preempt}"
LOG_DIR="${LOG_DIR:-/var/log/rexp-preempt}"
ENROOT_MOUNTS_DIR="${ENROOT_MOUNTS_DIR:-/etc/enroot/mounts.d}"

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

if [ -z "$HOOK_DIR" ] || [ "$HOOK_DIR" = "/" ] || [ "$HOOK_DIR" = "." ]; then
    echo "ERROR: invalid --hook-dir: '${HOOK_DIR}'" >&2
    exit 2
fi
case "$HOOK_DIR" in
    *[[:space:]]*)
        echo "ERROR: --hook-dir must not contain whitespace: '${HOOK_DIR}'" >&2
        exit 2
        ;;
esac
HOOK_DIR="${HOOK_DIR%/}"

if [ "$(id -u)" -ne 0 ]; then
    echo "ERROR: must run as root" >&2
    exit 1
fi

_is_rexp_hook_file() {
    local path="$1"
    [ -f "$path" ] && [ ! -L "$path" ] && grep -qF "$REXP_HOOK_MARKER" "$path" 2>/dev/null
}

_slurm_conf_references_hooks() {
    local conf="$1"
    local hdir="$2"
    [ -f "$conf" ] || return 1
    awk -v hdir="$hdir" '
        /^[[:space:]]*#/ { next }
        /^[[:space:]]*(Prolog|Epilog|TaskProlog)[[:space:]]*=/ {
            line = $0
            sub(/#.*/, "", line)
            sub(/^[^=]*=/, "", line)
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", line)
            if (index(line, hdir "/") > 0 || line == hdir) {
                found = 1
                exit 0
            }
        }
        END { exit(found ? 0 : 1) }
    ' "$conf"
}

if [ "$UNINSTALL" -eq 1 ]; then
    if _slurm_conf_references_hooks "$SLURM_CONF" "$HOOK_DIR"; then
        echo "ERROR: ${SLURM_CONF} still actively references hooks under ${HOOK_DIR}. Remove Prolog/Epilog/TaskProlog entries and run 'scontrol reconfigure' before uninstalling." >&2
        exit 1
    fi
    systemctl disable --now rexp-preemptd.service 2>/dev/null || true
    rm -f "$UNIT_DST"
    for hook_name in task_prolog.sh task_prolog_container.sh prolog.sh epilog.sh; do
        hook_path="${HOOK_DIR}/${hook_name}"
        if [ -e "$hook_path" ] || [ -L "$hook_path" ]; then
            if _is_rexp_hook_file "$hook_path"; then
                rm -f "$hook_path"
            else
                echo "WARNING: refusing to delete non-REXP hook file ${hook_path} (missing '${REXP_HOOK_MARKER}' marker)" >&2
            fi
        fi
    done
    rm -f "${ENROOT_MOUNTS_DIR}/50-rexp-task-prolog.fstab" 2>/dev/null || true
    rm -f "$PREEMPT_ENV_FILE" 2>/dev/null || true
    if [ "$CONF_DIR" != "/etc/rexp" ]; then
        rm -f "${CONF_DIR}/preempt.env" 2>/dev/null || true
    fi
    rmdir "$HOOK_DIR" 2>/dev/null || true
    systemctl daemon-reload
    echo "Uninstalled rexp-preemptd service and REXP Slurm hooks from ${HOOK_DIR}."
    echo "Remember to verify ${SLURM_CONF} and run: scontrol reconfigure"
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

# Pre-check target hook paths BEFORE installing anything so we never partially clobber third-party site hooks
for hook_name in task_prolog.sh prolog.sh epilog.sh; do
    dst_path="${HOOK_DIR}/${hook_name}"
    if [ -e "$dst_path" ] || [ -L "$dst_path" ]; then
        if ! _is_rexp_hook_file "$dst_path"; then
            echo "ERROR: refusing to overwrite non-REXP hook file at ${dst_path} (missing '${REXP_HOOK_MARKER}' marker)" >&2
            exit 1
        fi
    fi
done

_install_hook_atomic() {
    local src="$1"
    local dst="$2"
    if [ -e "$dst" ] || [ -L "$dst" ]; then
        if ! _is_rexp_hook_file "$dst"; then
            echo "ERROR: refusing to overwrite non-REXP hook file at ${dst} (missing '${REXP_HOOK_MARKER}' marker)" >&2
            exit 1
        fi
    fi
    local tmp_file
    tmp_file="$(mktemp "${dst}.tmp.XXXXXX")"
    if grep -qF "$REXP_HOOK_MARKER" "$src" 2>/dev/null; then
        cp "$src" "$tmp_file"
    else
        awk -v marker="$REXP_HOOK_MARKER" 'NR==1 { print; print marker; next } { print }' "$src" > "$tmp_file"
    fi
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
_install_hook_atomic "$SCRIPT_DIR/task_prolog_container.sh" "$HOOK_DIR/task_prolog_container.sh"
_install_hook_atomic "$SCRIPT_DIR/prolog.sh" "$HOOK_DIR/prolog.sh"
_install_hook_atomic "$SCRIPT_DIR/epilog.sh" "$HOOK_DIR/epilog.sh"

# 2b. If Enroot is installed, bind-mount POSIX no-op task_prolog_container.sh into containers using HOOK_DIR
if [ -d "$ENROOT_MOUNTS_DIR" ]; then
    FSTAB_DST="${ENROOT_MOUNTS_DIR}/50-rexp-task-prolog.fstab"
    FSTAB_TMP="$(mktemp "${FSTAB_DST}.tmp.XXXXXX")"
    printf '%s/task_prolog_container.sh %s/task_prolog.sh none x-create=file,bind,ro,nosuid,nodev,private 0 -1\n' \
        "$HOOK_DIR" "$HOOK_DIR" > "$FSTAB_TMP"
    chmod 0644 "$FSTAB_TMP"
    mv -f "$FSTAB_TMP" "$FSTAB_DST"
fi

# 2c. Write root-owned 0644 /etc/rexp/preempt.env (matching task_prolog.sh) when GATE_DST
# overrides the default path, and remove any stale preempt.env when installing default GATE_DST.
mkdir -p "$CONF_DIR"
ENV_DST="$PREEMPT_ENV_FILE"
ENV_DIR="$(dirname "$ENV_DST")"
if [ "$GATE_DST" != "/usr/local/lib/rexp/librexp_gpu_gate.so" ]; then
    if mkdir -p "$ENV_DIR" 2>/dev/null && ENV_TMP="$(mktemp "${ENV_DST}.tmp.XXXXXX" 2>/dev/null)"; then
        printf 'REXP_GATE_LIB=%s\n' "$GATE_DST" > "$ENV_TMP"
        chown root:root "$ENV_TMP" 2>/dev/null || true
        chmod 0644 "$ENV_TMP"
        mv -f "$ENV_TMP" "$ENV_DST"
    elif [ "$CONF_DIR" != "/etc/rexp" ]; then
        ENV_FALLBACK="${CONF_DIR}/preempt.env"
        ENV_TMP="$(mktemp "${ENV_FALLBACK}.tmp.XXXXXX")"
        printf 'REXP_GATE_LIB=%s\n' "$GATE_DST" > "$ENV_TMP"
        chown root:root "$ENV_TMP" 2>/dev/null || true
        chmod 0644 "$ENV_TMP"
        mv -f "$ENV_TMP" "$ENV_FALLBACK"
    else
        echo "ERROR: failed to write ${ENV_DST}" >&2
        exit 1
    fi
else
    rm -f "$ENV_DST" 2>/dev/null || true
    if [ "$CONF_DIR" != "/etc/rexp" ]; then
        rm -f "${CONF_DIR}/preempt.env" 2>/dev/null || true
    fi
fi

# 3. Generate /etc/rexp/preempt.yaml if absent
mkdir -p "$CONF_DIR" "$RUNTIME_DIR" "$STATE_DIR" "$LOG_DIR"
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
        echo "runtime_dir: ${RUNTIME_DIR}"
        echo "state_db_path: ${STATE_DIR}/state.db"
        echo "borrow_log_dir: ${LOG_DIR}"
        echo "use_systemd_scope: true"
        if [ -n "$BORROW_USER" ]; then
            echo "default_borrow_user: \"${BORROW_USER}\""
        fi
    } > "$CONF_FILE"
    chmod 0644 "$CONF_FILE"
fi

# 4. Install and enable systemd service (render configured REXP_BIN & CONF_FILE)
mkdir -p "$(dirname "$UNIT_DST")"
awk -v bin="$REXP_BIN" -v cfg="$CONF_FILE" '
    /^ExecStart=/ {
        print "ExecStart=" bin " preempt daemon --config " cfg
        next
    }
    { print }
' "$SCRIPT_DIR/rexp-preemptd.service" > "${UNIT_DST}.tmp"
chmod 0644 "${UNIT_DST}.tmp"
mv -f "${UNIT_DST}.tmp" "$UNIT_DST"
systemctl daemon-reload
systemctl enable --now rexp-preemptd.service

echo "Installed rexp-preemptd successfully."
echo "Add the following lines to ${SLURM_CONF} (after backing up slurm.conf) and run 'scontrol reconfigure':"
echo "  Prolog=${HOOK_DIR}/prolog.sh"
echo "  Epilog=${HOOK_DIR}/epilog.sh"
echo "  TaskProlog=${HOOK_DIR}/task_prolog.sh"
