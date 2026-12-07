#!/usr/bin/env bash
# One-time privileged preparation; all experiment code and submissions run as members.
set -euo pipefail
umask 077
[[ $EUID -eq 0 ]] || { echo 'Run with sudo.' >&2; exit 1; }
bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
base=/opt/rexp-lab-test
source_env=/home/wangshihao/miniconda3/envs/llada-complement32
test_env=$base/gpu-test-env
cli=$base/runtime/bin/rexp
[[ -x "$cli" && -d "$source_env" && -d "$bundle/scheduling" ]] || { echo 'Required test installation/source is missing.' >&2; exit 1; }
systemctl is-active --quiet rexp-lab-test.service
# The unprivileged runner reads the node timezone from this non-secret config.
# Keep node credentials and the SQLite control directory private.
chmod 0644 /srv/rexp-lab-test/configs/platform.yaml
for member in rexp-test-a rexp-test-b; do
  id "$member" >/dev/null
  [[ -f "$bundle/$member.pub" ]] || { echo "Missing temporary public key: $member" >&2; exit 1; }
done
if [[ ! -e "$test_env" ]]; then
  echo 'Creating a separate, read-only GPU test environment from the existing compatible environment (about 6.7 GB); no downloads or changes to the original.'
  mkdir -m 0755 "$test_env"
  cp -a --reflink=auto "$source_env/." "$test_env/"
  chown -R root:root "$test_env"
  chmod -R a+rX,go-w "$test_env"
  touch "$test_env/.rexp-lab-test-copy"
elif [[ ! -f "$test_env/.rexp-lab-test-copy" ]]; then
  echo 'An incomplete/unrecognized test environment exists. Stop and inspect it before retrying.' >&2
  exit 1
fi
for member in rexp-test-a rexp-test-b; do
  home=$(getent passwd "$member" | cut -d: -f6)
  group=$(id -gn "$member")
  project="$home/scheduling-playground-${member##*-}"
  install -d -m 0700 -o "$member" -g "$group" "$home/.ssh"
  key=$(cat "$bundle/$member.pub")
  if ! grep -Fq -- "$key" "$home/.ssh/authorized_keys" 2>/dev/null; then
    printf 'restrict %s\n' "$key" >> "$home/.ssh/authorized_keys"
  fi
  chown "$member:$group" "$home/.ssh/authorized_keys"
  chmod 0600 "$home/.ssh/authorized_keys"
  if [[ ! -e "$project" ]]; then
    cp -a "$bundle/scheduling" "$project"
    chown -R "$member:$group" "$project"
    chmod -R u+rwX,go-rwx "$project"
  fi
  # Execute copied Python and all user code only AFTER switching to the member UID.
  /usr/sbin/runuser -u "$member" -- "$test_env/bin/python" -c 'import torch,yaml,pydantic,rich; assert torch.cuda.is_available(); print("CUDA environment ready:",torch.__version__,torch.cuda.device_count())'
done
for member in rexp-test-a rexp-test-b; do
  home=$(getent passwd "$member" | cut -d: -f6)
  /usr/sbin/runuser -u "$member" -- env REXP_LAB_SOCKET=/run/rexp-lab-test/control.sock "$base/runtime/bin/python" "$home/scheduling-playground-${member##*-}/tools/seed-member.py" smoke
done
for slot in 1 2 3 4; do
  for member in rexp-test-a rexp-test-b; do
    home=$(getent passwd "$member" | cut -d: -f6)
    /usr/sbin/runuser -u "$member" -- env REXP_LAB_SOCKET=/run/rexp-lab-test/control.sock "$base/runtime/bin/python" "$home/scheduling-playground-${member##*-}/tools/seed-member.py" long --slot "$slot"
  done
done
echo 'Ready: two completed GPU smoke tests plus eight long scheduling experiments. Use Web to manage priorities/pause/resume.'
