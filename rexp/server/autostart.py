"""Explicit opt-in Linux boot service for one platform root."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from rexp.core.config import _atomic_write, load_platform_config
from rexp.core.paths import Paths

MARKER = '# Managed by rexprun; scheduler boot service.\n'


def _supported() -> bool:
    return platform.system() == 'Linux' and Path('/run/systemd/system').is_dir() and bool(shutil.which('systemctl'))


def _system() -> bool:
    return os.getuid() == 0


def _name(paths: Paths) -> str:
    return 'rexp-' + hashlib.sha256(str(paths.root).encode()).hexdigest()[:12] + '.service'


def _unit_path(paths: Paths) -> Path:
    folder = Path('/etc/systemd/system') if _system() else Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config') / 'systemd/user'
    return folder / _name(paths)


def _environment() -> dict:
    env = dict(os.environ)
    if not _system():
        runtime = Path('/run/user') / str(os.getuid())
        env.setdefault('XDG_RUNTIME_DIR', str(runtime))
        env.setdefault('DBUS_SESSION_BUS_ADDRESS', f'unix:path={runtime}/bus')
    return env


def _run(args: list[str], *, check=True, timeout=15):
    try:
        result = subprocess.run(args, env=_environment(), capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f'Could not contact systemd: {exc}') from exc
    if check and result.returncode:
        raise RuntimeError((result.stderr or result.stdout or 'systemd command failed').strip()[-2000:])
    return result


def _ctl(*args: str, **kwargs):
    return _run(['systemctl', *([] if _system() else ['--user']), *args], **kwargs)


def _quote(value: str, *, command=False) -> str:
    if any(c in value for c in '\n\r\0'):
        raise ValueError('Service paths must not contain newlines or NUL')
    value = value.replace('\\', '\\\\').replace('"', '\\"').replace('%', '%%')
    if command:
        value = value.replace('$', '$$')
    return '"' + value + '"'


def unit_text(paths: Paths) -> str:
    cfg = load_platform_config(paths)
    python = str(Path(sys.executable).absolute())
    executable = ' '.join(_quote(v, command=True) for v in [python, '-m', 'rexp', 'start', '--foreground', '--resume-interrupted'])
    log = str(paths.internal_dir() / 'scheduler.log')
    path = str(Path(python).parent) + ':/usr/local/bin:/usr/bin:/bin'
    return MARKER + f'''[Unit]
Description=REXP experiment scheduler
After=network.target

[Service]
Type=simple
WorkingDirectory={str(paths.root).replace('%', '%%')}
Environment={_quote('PLATFORM_ROOT=' + str(paths.root))}
Environment={_quote('PATH=' + path)}
Environment=PYTHONUNBUFFERED=1
ExecStart={executable}
KillMode=mixed
KillSignal=SIGTERM
TimeoutStopSec={max(30, int(cfg.stop_timeout_seconds) + 30)}
Restart=on-failure
RestartSec=10
StandardOutput=append:{log.replace('%', '%%')}
StandardError=append:{log.replace('%', '%%')}

[Install]
WantedBy={'multi-user.target' if _system() else 'default.target'}
'''


def _username() -> str:
    import pwd
    return pwd.getpwuid(os.getuid()).pw_name


def _linger() -> bool:
    if _system():
        return True
    user = _username()
    return _run(['loginctl', 'show-user', user, '--property=Linger', '--value'], check=False).stdout.strip() == 'yes'


def status(paths: Paths) -> dict:
    supported = _supported()
    info = {'supported': supported, 'installed': False, 'enabled': False, 'active': False,
            'boot_ready': False, 'manager': 'systemd' if supported else None,
            'platform_root': str(paths.root), 'log_path': str(paths.internal_dir() / 'scheduler.log')}
    if not supported:
        return {**info, 'message': 'Boot autostart currently requires Linux with systemd. Use rexp start on this host.'}
    unit = _unit_path(paths)
    info.update(unit_name=_name(paths), unit_path=str(unit), scope='system' if _system() else 'user')
    if not unit.exists():
        return info
    if not unit.read_text(encoding='utf-8').startswith(MARKER):
        return {**info, 'message': 'Service name is occupied by an unmanaged unit; it will not be overwritten.'}
    info['installed'] = True
    try:
        info['enabled'] = _ctl('is-enabled', _name(paths), check=False).stdout.strip() == 'enabled'
        info['active'] = _ctl('is-active', _name(paths), check=False).returncode == 0
        info['boot_ready'] = info['enabled'] and _linger()
    except RuntimeError as exc:
        info['message'] = str(exc)
    return info


def configure(paths: Paths, enabled: bool) -> dict:
    if not _supported():
        raise RuntimeError(status(paths)['message'])
    unit = _unit_path(paths)
    previous = unit.read_text(encoding='utf-8') if unit.exists() else None
    if previous is not None and not previous.startswith(MARKER):
        raise RuntimeError('Refusing to overwrite an unmanaged systemd unit')
    if not enabled:
        if previous is not None:
            _ctl('disable', _name(paths))
        return status(paths)  # Disabling boot registration never stops current experiments.
    if not _linger():
        user = _username()
        try:
            _run(['loginctl', 'enable-linger', user])
        except RuntimeError as exc:
            raise RuntimeError(f'Boot before SSH login requires lingering. Run sudo loginctl enable-linger {user}, then retry. {exc}') from exc
        if not _linger():
            raise RuntimeError('Lingering was not enabled; boot autostart has not been registered')
    paths.internal_dir().mkdir(parents=True, exist_ok=True)
    _atomic_write(unit, unit_text(paths))
    try:
        _ctl('daemon-reload')
        _ctl('enable', _name(paths))
    except RuntimeError:
        if previous is None:
            unit.unlink(missing_ok=True)
        else:
            _atomic_write(unit, previous)
        _ctl('daemon-reload', check=False)
        raise
    from rexp.server.services import scheduler_info
    if not scheduler_info(paths)['alive']:
        _ctl('start', _name(paths))
    return status(paths)


def start_managed(paths: Paths) -> bool:
    if not _supported() or not _unit_path(paths).exists():
        return False
    if not _unit_path(paths).read_text(encoding='utf-8').startswith(MARKER):
        return False
    _ctl('start', _name(paths))
    return True


def stop_managed(paths: Paths) -> bool:
    if not _supported() or not _unit_path(paths).exists():
        return False
    if not _unit_path(paths).read_text(encoding='utf-8').startswith(MARKER):
        return False
    if _ctl('is-active', _name(paths), check=False).returncode:
        return False
    _ctl('stop', _name(paths), timeout=load_platform_config(paths).stop_timeout_seconds + 60)
    return True
