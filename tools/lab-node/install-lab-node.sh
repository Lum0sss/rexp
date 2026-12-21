#!/usr/bin/env bash
# Standardized Linux multi-user REXP lab node onboarding script.
# Installs a trusted root-owned Node Agent (single daemon: HTTP API + member broker + embedded scheduler),
# optionally registers NAS shared_roots, and emits root-only registration metadata for the Central Hub.
set -euo pipefail
umask 077

node_id="$(hostname -s)"
runtime="/opt/rexp-lab"
data="/srv/rexp-lab"
service="rexp-lab-node"
host="127.0.0.1"
port="auto"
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
start_scheduler=0
enable_boot=0
join_url=""
join_token=""
description=""
emit_code=0
declare -a shared_roots=()

usage() {
  cat <<'EOF'
Usage: sudo bash install-lab-node.sh [OPTIONS]

Options:
  --node-id NAME              Logical node ID (default: hostname -s)
  --root DIR                  Local node data root (default: /srv/rexp-lab)
  --runtime DIR               Root-owned runtime venv dir (default: /opt/rexp-lab)
  --service NAME              systemd service name (default: rexp-lab-node)
  --host ADDR                 API bind address (default: 127.0.0.1)
  --port PORT                 API bind port (default: auto, prefers 8787)
  --tls-cert PATH             TLS certificate for non-loopback binding
  --tls-key PATH              TLS private key for non-loopback binding
  --allow-http                Allow plain HTTP on a trusted private LAN
  --start-scheduler           Start the embedded scheduler automatically with the daemon
  --enable-boot               Enable systemd unit on boot (opt-in; default OFF)
  --shared-root NAME=/PATH    Register a NAS/shared storage root (repeatable)
  --package SPEC_OR_WHEEL     Package dir, git URL, wheel, or PyPI spec (default: local repo or GitHub)
  --join HUB_URL              Auto-register this node with a Central Hub after startup
  --join-token TOKEN          One-time join token issued by the Central Hub
  --emit-code                 Print a one-line rexp-node:// connection code (for Hub-pull onboarding)
  --description TEXT          Optional human-readable node description for the Hub
  -h, --help                  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --node-id) node_id="$2"; shift 2 ;;
    --root) data="$2"; shift 2 ;;
    --runtime) runtime="$2"; shift 2 ;;
    --service) service="$2"; shift 2 ;;
    --host) host="$2"; shift 2 ;;
    --port) port="$2"; shift 2 ;;
    --tls-cert) tls_cert="$2"; shift 2 ;;
    --tls-key) tls_key="$2"; shift 2 ;;
    --allow-http) allow_http=1; shift ;;
    --start-scheduler) start_scheduler=1; shift ;;
    --enable-boot) enable_boot=1; shift ;;
    --shared-root) shared_roots+=("$2"); shift 2 ;;
    --package) package_spec="$2"; shift 2 ;;
    --join) join_url="$2"; shift 2 ;;
    --join-token) join_token="$2"; shift 2 ;;
    --emit-code) emit_code=1; shift ;;
    --description) description="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${EUID} -ne 0 ]]; then
  echo "Run this installer as root (sudo)." >&2
  exit 1
fi

unit="/etc/systemd/system/${service}.service"
run_dir="/run/${service}"
socket_path="${run_dir}/control.sock"

if [[ -n "$join_url" || -n "$join_token" ]]; then
  [[ -n "$join_url" && -n "$join_token" ]] || { echo "Provide both --join and --join-token together." >&2; exit 1; }
fi

reuse_existing=0
if [[ ( -n "$join_url" || $emit_code -eq 1 ) && -f "$unit" && -f "$data/.platform/node-registration.json" && -x "$runtime/runtime/bin/python" ]]; then
  existing_port="$(sed -n 's/.*--port \([0-9][0-9]*\).*/\1/p' "$unit" | head -n 1)"
  if [[ -n "$existing_port" ]]; then
    port="$existing_port"
    if grep -q -- "--tls-cert" "$unit"; then
      tls_cert="existing"
    fi
    reuse_existing=1
    echo "Existing node installation detected at ${data} (port ${port}); reusing it and registering with Central Hub..."
    systemctl start "$service"
  fi
fi

if [[ $reuse_existing -eq 0 ]]; then
for target in "$runtime" "$data" "$unit" "$run_dir"; do
  if [[ -e "$target" || -L "$target" ]]; then
    echo "Refusing existing path: $target (no changes made)." >&2
    exit 1
  fi
done

for cmd in /usr/bin/python3 /usr/bin/systemctl; do
  [[ -x "$cmd" ]] || { echo "Missing prerequisite: $cmd" >&2; exit 1; }
done

if [[ "$port" == "auto" ]]; then
  port="$(/usr/bin/python3 - "$host" <<'PY'
import socket, sys
bind_host = sys.argv[1]
if bind_host in ("", "localhost"):
    bind_host = "127.0.0.1"
for candidate in [*range(8787, 8800), 0]:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((bind_host, candidate))
        chosen = s.getsockname()[1]
        s.close()
        print(chosen)
        sys.exit(0)
    except OSError:
        s.close()
raise SystemExit("Unable to allocate a free TCP port on " + bind_host)
PY
)"
  echo "Auto-selected node API port: ${port}"
elif command -v ss >/dev/null 2>&1 && ss -Hltn "sport = :$port" | read -r _; then
  echo "Port $port is already in use (no changes made)." >&2
  exit 1
fi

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

if [[ -n "$tls_cert" || -n "$tls_key" ]]; then
  [[ -f "$tls_cert" && -f "$tls_key" ]] || { echo "Both --tls-cert and --tls-key must exist." >&2; exit 1; }
fi

install -d -m 0755 "$runtime"
if [[ $has_stdlib_venv -eq 1 ]]; then
  /usr/bin/python3 -m venv "$runtime/runtime"
  "$runtime/runtime/bin/python" -m pip install --upgrade pip
  "$runtime/runtime/bin/python" -m pip install "$package_spec"
else
  "$uv_bin" venv --python /usr/bin/python3 "$runtime/runtime"
  "$uv_bin" pip install --python "$runtime/runtime/bin/python" "$package_spec"
fi
chmod -R a+rX,go-w "$runtime"
chmod 0755 "$runtime/runtime"

install -d -m 0700 "$data"
export PLATFORM_ROOT="$data"
export REXP_HOME="$data/.platform/service-home"

"$runtime/runtime/bin/rexp" init --root "$data" --node-id "$node_id" --yes --skip-default-env
"$runtime/runtime/bin/rexp" api init --multi-user --socket "$socket_path" > "$data/.platform/node-registration.json"
chmod 0644 "$data/configs/platform.yaml"
chmod 0600 "$data/.platform/node-registration.json"

for entry in "${shared_roots[@]}"; do
  if [[ "$entry" != *=* ]]; then
    echo "Invalid --shared-root format (expected NAME=/abs/path): $entry" >&2
    exit 1
  fi
  s_name="${entry%%=*}"
  s_path="${entry#*=}"
  "$runtime/runtime/bin/rexp" api storage-add "$s_name" --path "$s_path" >/dev/null
done

serve_args="--host ${host} --port ${port}"
if [[ -n "$tls_cert" ]]; then
  serve_args="${serve_args} --tls-cert ${tls_cert} --tls-key ${tls_key}"
elif [[ $allow_http -eq 1 ]]; then
  serve_args="${serve_args} --allow-http"
fi
if [[ $start_scheduler -eq 1 ]]; then
  serve_args="${serve_args} --start-scheduler"
fi

cat > "$unit" <<UNIT
[Unit]
Description=REXP Lab Node Service (${node_id})
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=root
Group=root
WorkingDirectory=/
Environment=PLATFORM_ROOT=${data}
Environment=REXP_HOME=${data}/.platform/service-home
Environment=PATH=${runtime}/runtime/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib
ExecStart=${runtime}/runtime/bin/rexp api serve ${serve_args}
RuntimeDirectory=${service}
RuntimeDirectoryMode=0755
UMask=0077
KillMode=mixed
TimeoutStopSec=180
Restart=on-failure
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
fi

scheme="http"
[[ -n "$tls_cert" ]] && scheme="https"
probe_host="$host"
[[ "$probe_host" == "0.0.0.0" || "$probe_host" == "::" ]] && probe_host="127.0.0.1"

if ! "$runtime/runtime/bin/python" - "$data/.platform/node-registration.json" "${scheme}://${probe_host}:${port}/api/v1/info" "$node_id" "$service" <<'PY'
import json, ssl, sys, time
from urllib.request import Request, urlopen

reg_path, url, expected_node_id, svc_name = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
reg = json.load(open(reg_path))
ctx = ssl._create_unverified_context() if url.startswith("https://") else None
for _ in range(40):
    try:
        req = Request(url, headers={"Authorization": "Bearer " + reg["token"]})
        with urlopen(req, timeout=2, context=ctx) as resp:
            info = json.load(resp)
        assert info["multi_user"] and info["node_instance_id"] == reg["node_instance_id"]
        assert info["node_id"] == expected_node_id
        print("Node daemon healthy.")
        print("  node_id:", info["node_id"])
        print("  node_instance_id:", info["node_instance_id"])
        print("  daemon_mode:", info.get("daemon_mode"))
        print("  shared_roots:", len(info.get("storage", {}).get("shared_roots", [])))
        break
    except Exception:
        time.sleep(0.25)
else:
    raise SystemExit("Node daemon did not become healthy; check: sudo journalctl -u " + svc_name)
PY
then
  journalctl -u "$service" -n 25 --no-pager >&2 || true
  exit 1
fi

echo ""
api_advertised="${scheme}://${probe_host}:${port}"
if [[ -n "$join_url" ]]; then
  "$runtime/runtime/bin/python" - "$data/.platform/node-registration.json" "${join_url%/}/api/v1/hub/nodes/join" "$join_token" "$api_advertised" "$node_id" "$description" <<'PY'
import json, ssl, sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

reg_path, endpoint, jtok, api_url, node_id, desc = sys.argv[1:7]
reg = json.load(open(reg_path))
payload = json.dumps({
    "join_token": jtok,
    "api_url": api_url,
    "token": reg["token"],
    "node_id": node_id,
    "description": desc,
}).encode("utf-8")
req = Request(endpoint, data=payload, headers={"Content-Type": "application/json"}, method="POST")
ctx = ssl._create_unverified_context() if endpoint.startswith("https://") else None
try:
    with urlopen(req, timeout=15, context=ctx) as resp:
        joined = json.load(resp)
    print("Registered with Central Hub:", joined.get("node_id"), "->", joined.get("api_url"))
except HTTPError as exc:
    raw = exc.read().decode("utf-8", errors="replace")
    try:
        msg = json.loads(raw).get("error") or raw
    except Exception:
        msg = raw or str(exc)
    raise SystemExit(
        f"Central Hub registration failed (HTTP {exc.code}): {msg}\n"
        "Tip: Generate a fresh join command on the Hub Web UI and run it again (the installed local node will be reused automatically)."
    )
except URLError as exc:
    raise SystemExit(f"Could not reach Central Hub at {endpoint}: {exc}")
PY
fi

echo "Onboarding complete for node '${node_id}'."
echo "  Service:       systemctl status ${service}"
echo "  Member socket: ${socket_path}"
echo "  Member CLI:    ${runtime}/runtime/bin/rexp connect --socket ${socket_path}"
echo "  Registration:  ${data}/.platform/node-registration.json (root-only)"

if [[ -z "$join_url" || $emit_code -eq 1 ]]; then
  conn_code="$("$runtime/runtime/bin/python" - "$data/.platform/node-registration.json" "$api_advertised" "$node_id" "$description" <<'PY'
import base64, json, sys
reg_path, api_url, node_id, desc = sys.argv[1:5]
reg = json.load(open(reg_path))
raw = json.dumps({
    "v": 1,
    "api_url": api_url,
    "token": reg["token"],
    "node_id": node_id,
    "description": desc,
}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
print("rexp-node://" + base64.urlsafe_b64encode(raw).decode("ascii").rstrip("="))
PY
)"
  echo ""
  echo "=== One-Way Hub Connection Code (keep secret; paste into Hub Web UI) ==="
  echo "${conn_code}"
  echo "========================================================================"
fi
