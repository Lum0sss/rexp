#!/usr/bin/env bash
# Internal, isolated Linux test deployment. Never upgrades an existing Platform.
set -euo pipefail
umask 077
bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime=/opt/rexp-lab-test
data=/srv/rexp-lab-test
unit=/etc/systemd/system/rexp-lab-test.service
port=18787
if [[ ${EUID} -ne 0 ]]; then
  echo 'Run this reviewed installer with sudo. Do not send your sudo password to an Agent.' >&2
  exit 1
fi
for target in "$runtime" "$data" "$unit" /run/rexp-lab-test; do
  if [[ -e "$target" || -L "$target" ]]; then
    echo "Refusing existing test path: $target (no changes made)." >&2
    exit 1
  fi
done
for member in rexp-test-a rexp-test-b; do
  if getent passwd "$member" >/dev/null || [[ -e /home/$member ]]; then
    echo "Refusing existing test account/home: $member (no changes made)." >&2
    exit 1
  fi
done
if ss -Hltn "sport = :$port" | read -r _; then
  echo "Port $port is already in use (no changes made)." >&2
  exit 1
fi
for command in /usr/bin/python3 /usr/bin/systemctl /usr/sbin/useradd /usr/sbin/runuser; do
  [[ -x "$command" ]] || { echo "Missing prerequisite: $command" >&2; exit 1; }
done
if ! /usr/bin/python3 -c 'import ensurepip, venv' >/dev/null 2>&1; then
  python_minor=$(/usr/bin/python3 -c 'import sys; print("%s.%s" % sys.version_info[:2])')
  echo "Missing Python venv support. Install python${python_minor}-venv before retrying (no changes made)." >&2
  exit 1
fi
wheel=$(find "$bundle" -maxdepth 1 -type f -name 'rexprun-*.whl' -print)
[[ -f "$wheel" ]] || { echo 'Expected one internal wheel beside this script.' >&2; exit 1; }
(cd "$bundle" && sha256sum --check SHA256SUMS)

install -d -m 0755 "$runtime"
install -m 0644 "$wheel" "$runtime/$(basename -- "$wheel")"
# Verify again after copying into the trusted root-owned installation directory.
(cd "$runtime" && sha256sum --check "$bundle/SHA256SUMS")
/usr/bin/python3 -m venv "$runtime/runtime"
"$runtime/runtime/bin/python" -m pip install --index-url https://pypi.org/simple "$runtime/$(basename -- "$wheel")"
chmod -R a+rX,go-w "$runtime"
chmod 0755 "$runtime/runtime"
install -d -m 0700 "$data"
export PLATFORM_ROOT="$data"
export REXP_HOME="$data/.platform/service-home"
"$runtime/runtime/bin/rexp" init --root "$data" --node-id rexp-lab-test --yes --skip-default-env
"$runtime/runtime/bin/rexp" api init --multi-user --socket /run/rexp-lab-test/control.sock > "$data/.platform/web-connection.json"
chmod 0644 "$data/configs/platform.yaml"
chmod 0600 "$data/.platform/web-connection.json"
for member in rexp-test-a rexp-test-b; do
  /usr/sbin/useradd --create-home --shell /bin/bash "$member"
done
cat > "$unit" <<'UNIT'
[Unit]
Description=REXP isolated lab test node API and member broker
After=network.target

[Service]
Type=simple
User=root
Group=root
WorkingDirectory=/
Environment=PLATFORM_ROOT=/srv/rexp-lab-test
Environment=REXP_HOME=/srv/rexp-lab-test/.platform/service-home
Environment=PATH=/opt/rexp-lab-test/runtime/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ExecStart=/opt/rexp-lab-test/runtime/bin/rexp api serve --host 127.0.0.1 --port 18787
RuntimeDirectory=rexp-lab-test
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
systemctl start rexp-lab-test.service
# Do not enable at boot or start a GPU queue implicitly.
"$runtime/runtime/bin/python" - <<'PY'
import json,time
from urllib.request import Request,urlopen
file='/srv/rexp-lab-test/.platform/web-connection.json'
registration=json.load(open(file))
for attempt in range(40):
    try:
        req=Request('http://127.0.0.1:18787/api/v1/info',headers={'Authorization':'Bearer '+registration['token']})
        with urlopen(req,timeout=1) as response: info=json.load(response)
        assert info['multi_user'] and info['node_instance_id']==registration['node_instance_id']
        assert info.get('daemon_mode')=='single-daemon'
        print('Test API ready. Installation UUID:',info['node_instance_id'])
        break
    except (OSError,AssertionError): time.sleep(.25)
else: raise SystemExit('Test API did not become healthy; inspect journalctl -u rexp-lab-test.service')
PY
for member in rexp-test-a rexp-test-b; do
  /usr/sbin/runuser -u "$member" -- env REXP_LAB_SOCKET=/run/rexp-lab-test/control.sock "$runtime/runtime/bin/rexp" lab info
done
echo 'Isolated test node installed. Existing user commands, configs, environments and queues were not replaced.'
echo 'Scheduler is not started; no boot startup was enabled.'
echo 'Node credential: root-only /srv/rexp-lab-test/.platform/web-connection.json (do not post it in chat).'
echo 'Test accounts have no passwords or sudo rights. Use sudo -u rexp-test-a|rexp-test-b for local tests.'
