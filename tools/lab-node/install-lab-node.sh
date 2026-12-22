#!/usr/bin/env bash
# Standardized Linux multi-user REXP lab node onboarding script.
# Installs a trusted root-owned Node Agent (single daemon: HTTP API + member broker + embedded scheduler),
# optionally registers NAS shared_roots, and emits root-only registration metadata for the Central Hub.
set -euo pipefail
umask 077

default_node_id() {
  if command -v hostname >/dev/null 2>&1; then
    hostname -s 2>/dev/null && return 0
  fi
  if [[ -r /proc/sys/kernel/hostname ]]; then
    head -n 1 /proc/sys/kernel/hostname | cut -d. -f1 | tr -d '[:space:]'
    return 0
  fi
  if command -v uname >/dev/null 2>&1; then
    uname -n 2>/dev/null | cut -d. -f1 && return 0
  fi
  echo "${HOSTNAME:-rexp-node}" | cut -d. -f1
}

node_id="$(default_node_id)"
[[ -z "$node_id" ]] && node_id="rexp-node"
runtime="/opt/rexp-lab"
data="/srv/rexp-lab"
explicit_root=0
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
cloud_container=0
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
  --cloud-container           Shared rented container mode (AutoDL/cloud: logical user isolation, auto-detects torch env)
  --description TEXT          Optional human-readable node description for the Hub
  -h, --help                  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --node-id) node_id="$2"; shift 2 ;;
    --root) data="$2"; explicit_root=1; shift 2 ;;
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
    --cloud-container) cloud_container=1; shift ;;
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
has_systemd=0
if [[ -d /run/systemd/system ]] && command -v systemctl >/dev/null 2>&1; then
  has_systemd=1
fi

if [[ -n "$join_url" || -n "$join_token" ]]; then
  [[ -n "$join_url" && -n "$join_token" ]] || { echo "Provide both --join and --join-token together." >&2; exit 1; }
fi

reuse_existing=0
if [[ ( -n "$join_url" || $emit_code -eq 1 ) && -f "$data/.platform/node-registration.json" && -x "$runtime/runtime/bin/python" ]]; then
  existing_port=""
  if [[ $has_systemd -eq 1 && -f "$unit" ]]; then
    existing_port="$(sed -n 's/.*--port \([0-9][0-9]*\).*/\1/p' "$unit" | head -n 1)"
    if grep -q -- "--tls-cert" "$unit"; then
      tls_cert="existing"
    fi
  elif [[ -f "$data/.platform/start-daemon.sh" ]]; then
    existing_port="$(sed -n 's/.*--port \([0-9][0-9]*\).*/\1/p' "$data/.platform/start-daemon.sh" | head -n 1)"
    if grep -q -- "--tls-cert" "$data/.platform/start-daemon.sh"; then
      tls_cert="existing"
    fi
  fi
  if [[ -n "$existing_port" ]]; then
    port="$existing_port"
    reuse_existing=1
    echo "Existing node installation detected at ${data} (port ${port}); syncing config & code..."
    if [[ -d "$package_spec" && -f "$package_spec/pyproject.toml" ]]; then
      "$runtime/runtime/bin/python" -m pip install --no-deps --no-build-isolation "$package_spec" >/dev/null 2>&1 || true
    fi
    "$runtime/runtime/bin/python" - "$data" "$node_id" "$cloud_container" <<'PY'
import json, pathlib, sys
import yaml

root = pathlib.Path(sys.argv[1])
want_node_id = sys.argv[2]
want_cloud = bool(int(sys.argv[3]))

pcfg_file = root / "configs" / "platform.yaml"
if pcfg_file.is_file():
    pcfg = yaml.safe_load(pcfg_file.read_text(encoding="utf-8")) or {}
    if pcfg.get("node_id") != want_node_id:
        pcfg["node_id"] = want_node_id
        pcfg_file.write_text(yaml.safe_dump(pcfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

ctrl_file = root / ".platform" / "lab-control.json"
if ctrl_file.is_file():
    ctrl = json.loads(ctrl_file.read_text(encoding="utf-8"))
    changed = False
    if bool(ctrl.get("cloud_container")) != want_cloud:
        ctrl["cloud_container"] = want_cloud
        ctrl["multi_user"] = (not want_cloud)
        changed = True
    if want_cloud:
        (root / "users").mkdir(parents=True, exist_ok=True)
    if changed:
        ctrl_file.write_text(json.dumps(ctrl), encoding="utf-8")
PY
    if [[ $has_systemd -eq 1 ]]; then
      systemctl restart "$service"
    else
      install -d -m 0755 "$run_dir"
      if [[ -f "$data/.platform/node-daemon.pid" ]]; then
        old_pid="$(cat "$data/.platform/node-daemon.pid" 2>/dev/null || true)"
        if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
          kill "$old_pid" 2>/dev/null || true
          sleep 0.6
        fi
      fi
      nohup bash "$data/.platform/start-daemon.sh" >> "$data/.platform/node-daemon.log" 2>&1 < /dev/null &
      echo $! > "$data/.platform/node-daemon.pid"
    fi
  fi
fi

find_python3() {
  local cand
  for cand in \
    "$(command -v python3 2>/dev/null || true)" \
    /usr/bin/python3 \
    /usr/local/bin/python3 \
    /usr/local/python3*/bin/python3 \
    /root/miniconda3/bin/python3 \
    /opt/conda/bin/python3 \
    /usr/local/miniconda3/bin/python3; do
    [[ -n "$cand" && -x "$cand" ]] || continue
    if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

if [[ $reuse_existing -eq 0 ]]; then
if [[ -d "$runtime" && ! -e "$data" && ! -x "$runtime/runtime/bin/rexp" ]]; then
  echo "Cleaning up incomplete previous runtime at ${runtime}..."
  rm -rf "$runtime"
fi
check_targets=("$runtime" "$data" "$run_dir")
[[ $has_systemd -eq 1 ]] && check_targets+=("$unit")
for target in "${check_targets[@]}"; do
  if [[ -e "$target" || -L "$target" ]]; then
    echo "Refusing existing path: $target (no changes made)." >&2
    exit 1
  fi
done

py_bin="$(find_python3 || true)"
if [[ -z "$py_bin" ]]; then
  echo "Missing prerequisite: Python >= 3.10 not found." >&2
  exit 1
fi

if [[ $explicit_root -eq 0 && ! -e "$data" ]]; then
  relocated_root="$("$py_bin" - <<'PY'
import os, shutil
try:
    root_free_gb = shutil.disk_usage("/").free / (1024 ** 3)
except OSError:
    root_free_gb = 999.0
if root_free_gb < 10.0:
    for cand in ("/workspace", "/root/autodl-tmp", "/hy-tmp", "/data"):
        if os.path.isdir(cand) and os.access(cand, os.W_OK):
            try:
                if shutil.disk_usage(cand).free / (1024 ** 3) >= 15.0:
                    target = os.path.join(cand, "rexp-lab")
                    if not os.path.exists(target):
                        print(target)
                        break
            except OSError:
                continue
PY
)"
  if [[ -n "$relocated_root" ]]; then
    echo "Root filesystem '/' has < 10 GiB free; automatically placing node data root on large volume: ${relocated_root}"
    data="$relocated_root"
  fi
fi

if [[ "$port" == "auto" ]]; then
  port="$("$py_bin" - "$host" <<'PY'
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
if "$py_bin" -c 'import ensurepip, venv' >/dev/null 2>&1; then
  has_stdlib_venv=1
elif [[ -z "$uv_bin" ]]; then
  py_ver=$("$py_bin" -c 'import sys; print("%s.%s" % sys.version_info[:2])')
  echo "Missing Python venv support for ${py_bin} (and uv not found). Install python${py_ver}-venv or uv before retrying." >&2
  exit 1
fi

if [[ -n "$tls_cert" || -n "$tls_key" ]]; then
  [[ -f "$tls_cert" && -f "$tls_key" ]] || { echo "Both --tls-cert and --tls-key must exist." >&2; exit 1; }
fi

if [[ -z "${PIP_INDEX_URL:-}" && -z "${UV_INDEX_URL:-}" ]]; then
  selected_mirror="$("$py_bin" - <<'PY'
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
install_pkg() {
  if [[ $has_stdlib_venv -eq 1 ]]; then
    "$py_bin" -m venv "$runtime/runtime"
    if ! "$runtime/runtime/bin/python" -c 'import setuptools' >/dev/null 2>&1; then
      "$runtime/runtime/bin/python" -m pip install "setuptools>=68"
    fi
    "$runtime/runtime/bin/python" -m pip install --no-build-isolation "$package_spec"
  else
    "$uv_bin" venv --python "$py_bin" "$runtime/runtime"
    "$uv_bin" pip install --python "$runtime/runtime/bin/python" "$package_spec"
  fi
}
if ! install_pkg; then
  rm -rf "$runtime"
  exit 1
fi
chmod -R a+rX,go-w "$runtime"
chmod 0755 "$runtime/runtime"

install -d -m 0700 "$data"
export PLATFORM_ROOT="$data"
export REXP_HOME="$data/.platform/service-home"

"$runtime/runtime/bin/rexp" init --root "$data" --node-id "$node_id" --yes --skip-default-env
if [[ $cloud_container -eq 1 ]]; then
  "$runtime/runtime/bin/rexp" api init --cloud-container --socket "$socket_path" > "$data/.platform/node-registration.json"
else
  "$runtime/runtime/bin/rexp" api init --multi-user --socket "$socket_path" > "$data/.platform/node-registration.json"
fi
chmod 0644 "$data/configs/platform.yaml"
chmod 0600 "$data/.platform/node-registration.json"

if [[ $cloud_container -eq 1 ]]; then
  detected_torch_py=""
  for cand_py in \
    "$(command -v python 2>/dev/null || true)" \
    "$(command -v python3 2>/dev/null || true)" \
    /root/miniconda3/bin/python \
    /opt/conda/bin/python \
    /usr/local/miniconda3/bin/python \
    /root/miniconda3/envs/*/bin/python \
    /opt/conda/envs/*/bin/python \
    /usr/local/python3*/bin/python3 \
    /usr/bin/python3; do
    [[ -n "$cand_py" && -x "$cand_py" ]] || continue
    [[ "$cand_py" == "$runtime/"* ]] && continue
    if "$cand_py" -c 'import torch' >/dev/null 2>&1; then
      detected_torch_py="$cand_py"
      break
    fi
  done
  if [[ -n "$detected_torch_py" ]]; then
    echo "Auto-registering pre-installed container PyTorch environment as 'default': ${detected_torch_py}"
    "$runtime/runtime/bin/rexp" api env-add default --python "$detected_torch_py" --description "Container pre-installed PyTorch environment" >/dev/null || true
    "$runtime/runtime/bin/rexp" node env show default --refresh --json >/dev/null 2>&1 || true
  fi
fi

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

if [[ $has_systemd -eq 1 ]]; then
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
else
echo "No systemd init detected (container environment); starting node daemon in background..."
install -d -m 0755 "$run_dir"
cat > "$data/.platform/start-daemon.sh" <<SCRIPT
#!/usr/bin/env bash
set -euo pipefail
umask 077
mkdir -p "${run_dir}" && chmod 0755 "${run_dir}"
export PLATFORM_ROOT="${data}"
export REXP_HOME="${data}/.platform/service-home"
export PATH="${runtime}/runtime/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib:\${PATH:-}"
exec "${runtime}/runtime/bin/rexp" api serve ${serve_args}
SCRIPT
chmod 0700 "$data/.platform/start-daemon.sh"
nohup bash "$data/.platform/start-daemon.sh" >> "$data/.platform/node-daemon.log" 2>&1 < /dev/null &
echo $! > "$data/.platform/node-daemon.pid"
fi
fi

scheme="http"
[[ -n "$tls_cert" ]] && scheme="https"
probe_host="$host"
[[ "$probe_host" == "0.0.0.0" || "$probe_host" == "::" ]] && probe_host="127.0.0.1"

if ! "$runtime/runtime/bin/python" - "$data/.platform/node-registration.json" "${scheme}://${probe_host}:${port}/api/v1/info" "$node_id" "$service" "$has_systemd" "$data/.platform/node-daemon.log" <<'PY'
import json, ssl, sys, time
from urllib.request import Request, urlopen

reg_path, url, expected_node_id, svc_name, has_sd, log_file = sys.argv[1:7]
reg = json.load(open(reg_path))
ctx = ssl._create_unverified_context() if url.startswith("https://") else None
last_err = "no response"
for _ in range(40):
    try:
        req = Request(url, headers={"Authorization": "Bearer " + reg["token"]})
        with urlopen(req, timeout=2, context=ctx) as resp:
            info = json.load(resp)
        if not (info.get("multi_user") or info.get("cloud_container")):
            last_err = f"unexpected node mode: {info}"
            time.sleep(0.25)
            continue
        if info.get("node_instance_id") != reg["node_instance_id"]:
            last_err = f"node_instance_id mismatch ({info.get('node_instance_id')} != {reg['node_instance_id']})"
            time.sleep(0.25)
            continue
        if info.get("node_id") != expected_node_id:
            last_err = f"node_id mismatch (running daemon has {info.get('node_id')!r}, expected {expected_node_id!r})"
            time.sleep(0.25)
            continue
        print("Node daemon healthy.")
        print("  node_id:", info["node_id"])
        print("  node_instance_id:", info["node_instance_id"])
        print("  cloud_container:", bool(info.get("cloud_container")))
        print("  daemon_mode:", info.get("daemon_mode"))
        print("  shared_roots:", len(info.get("storage", {}).get("shared_roots", [])))
        break
    except Exception as exc:
        last_err = str(exc)
        time.sleep(0.25)
else:
    hint = f"sudo journalctl -u {svc_name}" if has_sd == "1" else f"cat {log_file}"
    raise SystemExit(f"Node daemon did not become healthy ({last_err}); check: {hint}")
PY
then
  if [[ $has_systemd -eq 1 ]]; then
    journalctl -u "$service" -n 25 --no-pager >&2 || true
  elif [[ -f "$data/.platform/node-daemon.log" ]]; then
    tail -n 30 "$data/.platform/node-daemon.log" >&2 || true
  fi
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
if [[ $has_systemd -eq 1 ]]; then
  echo "  Service:       systemctl status ${service}"
else
  echo "  Container PID: $(cat "$data/.platform/node-daemon.pid" 2>/dev/null || echo unknown) (log: ${data}/.platform/node-daemon.log)"
fi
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
