#!/usr/bin/env bash
# Standardized Linux Central Hub deployment script for REXP Lab.
# Installs REXP into an isolated venv, initializes local hub.db (never on NAS),
# configures a systemd service with Restart=always, and optionally schedules
# daily SQLite online backups to a NAS directory.
set -euo pipefail
umask 077

runtime="/opt/rexp-hub"
data="/var/lib/rexp-hub"
service="rexp-lab-hub"
host="0.0.0.0"
port="8800"
admin_user="labadmin"
admin_pass=""
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_candidate="$(cd -- "${script_dir}/../.." 2>/dev/null && pwd || true)"
if [[ -n "$repo_candidate" && -f "${repo_candidate}/pyproject.toml" && -d "${repo_candidate}/rexp" ]]; then
  package_spec="$repo_candidate"
else
  package_spec="git+https://github.com/Lum0sss/rexp.git"
fi
tls_cert=""
tls_key=""
allow_http=0
enable_boot=1
nas_backup_dir=""

usage() {
  cat <<'EOF'
Usage: sudo bash install-lab-hub.sh --admin-password <PASS> [OPTIONS]

Options:
  --admin USER                Initial Hub administrator username (default: labadmin)
  --admin-password PASS       Initial administrator password (min 6 chars; required)
  --data DIR                  Local Hub state directory (default: /var/lib/rexp-hub; NEVER on NAS)
  --runtime DIR               Root-owned runtime venv dir (default: /opt/rexp-hub)
  --service NAME              systemd service name (default: rexp-lab-hub)
  --host ADDR                 Bind address (default: 0.0.0.0)
  --port PORT                 Bind port (default: 8800)
  --tls-cert PATH             TLS certificate path (recommended for non-LAN)
  --tls-key PATH              TLS private key path
  --allow-http                Allow plain HTTP on a trusted private/EasyTier network
  --no-boot                   Do not enable systemd unit at boot
  --nas-backup-dir DIR        Optional NAS directory for daily SQLite online backups
  --package SPEC_OR_WHEEL     Package dir, git URL, wheel, or PyPI spec (default: local repo or GitHub)
  -h, --help                  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --admin) admin_user="$2"; shift 2 ;;
    --admin-password) admin_pass="$2"; shift 2 ;;
    --data) data="$2"; shift 2 ;;
    --runtime) runtime="$2"; shift 2 ;;
    --service) service="$2"; shift 2 ;;
    --host) host="$2"; shift 2 ;;
    --port) port="$2"; shift 2 ;;
    --tls-cert) tls_cert="$2"; shift 2 ;;
    --tls-key) tls_key="$2"; shift 2 ;;
    --allow-http) allow_http=1; shift ;;
    --no-boot) enable_boot=0; shift ;;
    --nas-backup-dir) nas_backup_dir="$2"; shift 2 ;;
    --package) package_spec="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${EUID} -ne 0 ]]; then
  echo "Run this installer as root (sudo)." >&2
  exit 1
fi
if [[ -z "$admin_pass" || ${#admin_pass} -lt 6 ]]; then
  echo "Provide --admin-password with at least 6 characters." >&2
  exit 1
fi
if [[ "$host" != "127.0.0.1" && "$host" != "localhost" && -z "$tls_cert" && $allow_http -eq 0 ]]; then
  echo "Non-loopback binding requires --tls-cert/--tls-key or --allow-http on a trusted LAN." >&2
  exit 1
fi
if [[ -n "$tls_cert" || -n "$tls_key" ]]; then
  [[ -f "$tls_cert" && -f "$tls_key" ]] || { echo "Both --tls-cert and --tls-key must exist." >&2; exit 1; }
fi

unit="/etc/systemd/system/${service}.service"
for target in "$runtime" "$data" "$unit"; do
  if [[ -e "$target" || -L "$target" ]]; then
    echo "Refusing existing path: $target (no changes made)." >&2
    exit 1
  fi
done

for cmd in /usr/bin/python3 /usr/bin/systemctl; do
  [[ -x "$cmd" ]] || { echo "Missing prerequisite: $cmd" >&2; exit 1; }
done
find_uv() {
  if command -v uv >/dev/null 2>&1; then
    command -v uv
    return 0
  fi
  if [[ -n "${SUDO_USER:-}" ]]; then
    local sudo_home
    sudo_home="$(getent passwd "$SUDO_USER" | cut -d: -f6 || true)"
    if [[ -n "$sudo_home" && -x "${sudo_home}/.local/bin/uv" ]]; then
      echo "${sudo_home}/.local/bin/uv"
      return 0
    fi
  fi
  if [[ -x "/root/.local/bin/uv" ]]; then
    echo "/root/.local/bin/uv"
    return 0
  fi
  return 1
}

uv_bin="$(find_uv || true)"
has_stdlib_venv=0
if /usr/bin/python3 -c 'import ensurepip, venv' >/dev/null 2>&1; then
  has_stdlib_venv=1
elif [[ -z "$uv_bin" ]]; then
  py_ver=$(/usr/bin/python3 -c 'import sys; print("%s.%s" % sys.version_info[:2])')
  echo "Missing Python venv support (and uv not found). Install python${py_ver}-venv or uv before retrying." >&2
  exit 1
fi

if [[ -z "${PIP_INDEX_URL:-}" && -z "${UV_INDEX_URL:-}" ]]; then
  selected_mirror="$(/usr/bin/python3 - <<'PY'
from urllib.request import Request, urlopen
import time

candidates = [
    "https://mirrors.aliyun.com/pypi/simple/",
    "https://repo.huaweicloud.com/repository/pypi/simple/",
    "https://mirrors.cloud.tencent.com/pypi/simple/",
    "https://pypi.org/simple/",
]
best_url, best_dt = "", 999.0
for url in candidates:
    t0 = time.monotonic()
    try:
        req = Request(url, method="HEAD", headers={"User-Agent": "rexp-installer/1"})
        with urlopen(req, timeout=2.5) as resp:
            if resp.status < 400:
                dt = time.monotonic() - t0
                if dt < best_dt:
                    best_dt, best_url = dt, url
                if dt < 0.8:
                    break
    except Exception:
        continue
print(best_url)
PY
)"
  if [[ -n "$selected_mirror" ]]; then
    export PIP_INDEX_URL="$selected_mirror"
    export UV_INDEX_URL="$selected_mirror"
    echo "Using PyPI index: ${selected_mirror}"
  fi
fi

install -d -m 0755 "$runtime"
if [[ $has_stdlib_venv -eq 1 ]]; then
  /usr/bin/python3 -m venv "$runtime/runtime"
  if ! "$runtime/runtime/bin/python" -c 'import setuptools' >/dev/null 2>&1; then
    "$runtime/runtime/bin/python" -m pip install "setuptools>=68"
  fi
  "$runtime/runtime/bin/python" -m pip install --no-build-isolation "$package_spec"
else
  "$uv_bin" venv --python /usr/bin/python3 "$runtime/runtime"
  "$uv_bin" pip install --python "$runtime/runtime/bin/python" "$package_spec"
fi

install -d -m 0700 "$data"
"$runtime/runtime/bin/rexp" hub init --dir "$data" --admin "$admin_user" --password "$admin_pass" >/dev/null

serve_args="--dir ${data} --host ${host} --port ${port}"
if [[ -n "$tls_cert" ]]; then
  serve_args="${serve_args} --tls-cert ${tls_cert} --tls-key ${tls_key}"
elif [[ $allow_http -eq 1 ]]; then
  serve_args="${serve_args} --allow-http"
fi

cat > "$unit" <<UNIT
[Unit]
Description=REXP Lab Central Hub
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=root
Group=root
WorkingDirectory=${data}
ExecStart=${runtime}/runtime/bin/rexp hub serve ${serve_args}
UMask=0077
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
UNIT

chmod 0644 "$unit"
systemctl daemon-reload
if [[ $enable_boot -eq 1 ]]; then
  systemctl enable "$service"
fi
systemctl start "$service"

# Optional daily SQLite online backup to NAS (keeps local hub.db off NFS while preserving disaster recovery).
if [[ -n "$nas_backup_dir" ]]; then
  backup_script="${runtime}/backup-hub-db.sh"
  cat > "$backup_script" <<BACKUP
#!/usr/bin/env bash
set -euo pipefail
mkdir -p "${nas_backup_dir}"
stamp=\$(date +%Y%m%d-%H%M%S)
dest="${nas_backup_dir}/hub-\${stamp}.db"
"${runtime}/runtime/bin/python" -c "import sqlite3; src=sqlite3.connect('${data}/hub.db'); dst=sqlite3.connect('\${dest}'); src.backup(dst); dst.close(); src.close()"
chmod 0600 "\${dest}" || true
# Keep the 14 most recent snapshots
ls -1t "${nas_backup_dir}"/hub-*.db 2>/dev/null | tail -n +15 | xargs -r rm -f
BACKUP
  chmod 0700 "$backup_script"

  cat > "/etc/systemd/system/${service}-backup.service" <<BSVC
[Unit]
Description=Daily SQLite online backup for REXP Lab Central Hub

[Service]
Type=oneshot
ExecStart=${backup_script}
BSVC

  cat > "/etc/systemd/system/${service}-backup.timer" <<BTMR
[Unit]
Description=Run REXP Lab Central Hub backup daily at 03:30

[Timer]
OnCalendar=*-*-* 03:30:00
Persistent=true

[Install]
WantedBy=timers.target
BTMR
  chmod 0644 "/etc/systemd/system/${service}-backup.service" "/etc/systemd/system/${service}-backup.timer"
  systemctl daemon-reload
  systemctl enable --now "${service}-backup.timer"
fi

scheme="http"
[[ -n "$tls_cert" ]] && scheme="https"
probe_host="$host"
[[ "$probe_host" == "0.0.0.0" || "$probe_host" == "::" ]] && probe_host="127.0.0.1"

"$runtime/runtime/bin/python" - "${scheme}://${probe_host}:${port}/api/v1/hub/health" <<'PY'
import json, ssl, sys, time
from urllib.request import urlopen

url = sys.argv[1]
ctx = ssl._create_unverified_context() if url.startswith("https://") else None
for _ in range(40):
    try:
        with urlopen(url, timeout=2, context=ctx) as resp:
            info = json.load(resp)
        assert info.get("status") == "ok"
        print("Central Hub healthy:", info)
        break
    except Exception:
        time.sleep(0.25)
else:
    raise SystemExit("Central Hub did not become healthy; check journalctl -u rexp-lab-hub")
PY

echo ""
echo "Central Hub installed successfully."
echo "  Web UI:   ${scheme}://${host}:${port}/"
echo "  Service:  systemctl status ${service}"
echo "  Admin:    ${admin_user}"
if [[ -n "$nas_backup_dir" ]]; then
  echo "  Backup:   daily at 03:30 -> ${nas_backup_dir} (last 14 snapshots kept)"
fi
