"""Opt-in Linux multi-user node broker. Scheduling remains entirely on this node."""
from __future__ import annotations
import base64
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import socketserver
import stat
import struct
from subprocess import TimeoutExpired
import tarfile
import threading
import time
import uuid

from rexp.core.config import load_platform_config
from rexp.core.paths import Paths
from rexp.core.state_store import StateStore, now_iso
from rexp.core.storage import create_run_dirs
from rexp.server import services

_LOCK = threading.RLock()


@contextmanager
def control_lock(paths: Paths):
    """Serialize control-file mutations across threads and processes."""
    with _LOCK:
        lock_file = paths.internal_dir() / 'lab-control.lock'
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if os.name != 'nt':
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.name != 'nt':
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _atomic_write_json(path: Path, payload: dict, mode: int = 0o600) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    fd = os.open(temporary, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, mode)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        json.dump(payload, stream)
    temporary.replace(path)


_TMP_README = (
    "# REXP Temporary Staging Directory (PLATFORM_ROOT/tmp)\n"
    "# All files and subdirectories here are strictly temporary.\n"
    "# Entries older than 7 days (by mtime) are automatically deleted by the node service.\n"
    "# Do NOT store important code, datasets, models, or experiment results here.\n"
)


def _clean_single_tmp_dir(tmp: Path, cutoff: float, *, uid_gid: tuple[int, int] | None = None) -> list[str]:
    if tmp.exists() and tmp.is_symlink():
        return []
    tmp.mkdir(parents=True, exist_ok=True)
    readme = tmp / "README.txt"
    if not readme.exists():
        readme.write_text(_TMP_README, encoding="utf-8")
        if uid_gid is not None and hasattr(os, "chown") and os.getuid() == 0:
            try:
                os.chown(readme, uid_gid[0], uid_gid[1], follow_symlinks=False)
            except OSError:
                pass
    removed: list[str] = []
    for entry in tmp.iterdir():
        if entry.name == "README.txt":
            continue
        try:
            st = entry.lstat()
            if st.st_mtime < cutoff:
                if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
                removed.append(entry.name)
        except OSError:
            pass
    return removed


def cleanup_tmp_dir(paths, *, max_age_seconds: float = 7 * 86400) -> list[str]:
    """Ensure PLATFORM_ROOT/tmp and active member ~/rexp/tmp dirs remove entries older than max_age_seconds."""
    cutoff = time.time() - max_age_seconds
    removed = _clean_single_tmp_dir(paths.tmp_dir(), cutoff)
    extra_tmps: set[Path] = set()
    ws_map = _load_workspaces(paths)
    for ws_str in ws_map.values():
        p = Path(ws_str) / "tmp"
        if p.is_dir() and not p.is_symlink():
            extra_tmps.add(p)
    users_root = paths.root / "users"
    if users_root.is_dir() and not users_root.is_symlink():
        for child in users_root.iterdir():
            p = child / "rexp" / "tmp"
            if p.is_dir() and not p.is_symlink():
                extra_tmps.add(p)
    if paths.state_db().is_file():
        store = StateStore(paths)
        try:
            for r in store.list_runs():
                rd = r.get("run_dir")
                if rd:
                    # <ws>/runs/<project>/<version>/<run_id> -> parents[3] is <ws>
                    rp = Path(rd)
                    if len(rp.parents) >= 4:
                        cand = rp.parents[3] / "tmp"
                        if cand.is_dir() and not cand.is_symlink():
                            extra_tmps.add(cand)
        except Exception:
            pass
        finally:
            store.close()
    for extra in sorted(extra_tmps):
        if extra != paths.tmp_dir():
            _clean_single_tmp_dir(extra, cutoff)
    return removed


def settings(paths):
    file = paths.internal_dir() / 'lab-control.json'
    return json.loads(file.read_text()) if file.exists() else None


def is_cloud_container(paths: Paths) -> bool:
    data = settings(paths)
    return bool(data and data.get('cloud_container'))


def _load_workspaces(paths: Paths) -> dict[str, str]:
    file = paths.internal_dir() / 'lab-workspaces.json'
    if not file.is_file():
        return {}
    try:
        raw = json.loads(file.read_text(encoding='utf-8'))
        return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def member_workspace_info(paths: Paths, uid: int) -> dict | None:
    import pwd
    try:
        user = pwd.getpwuid(uid)
    except KeyError:
        return None
    home = Path(user.pw_dir)
    configured = _load_workspaces(paths).get(str(uid))
    entry = Path(configured) if configured else (home / 'rexp')
    is_link = entry.is_symlink()
    exists = entry.exists()
    resolved = str(entry.resolve()) if exists else str(entry)
    return {
        'username': user.pw_name,
        'uid': uid,
        'workspace_dir': str(entry),
        'resolved_dir': resolved,
        'custom_configured': bool(configured),
        'is_symlink': is_link,
        'exists': exists,
        'disk': _disk_stats(Path(resolved) if exists else home),
        'home_disk': _disk_stats(home),
    }


def set_member_workspace(paths: Paths, uid: int, workspace_path: str | None) -> dict:
    import pwd
    user = pwd.getpwuid(uid)
    data = settings(paths) or {}
    if data.get('multi_user') and uid == 0:
        raise PermissionError('Root cannot configure a member workspace')
    with control_lock(paths):
        ws_map = _load_workspaces(paths)
        if not workspace_path:
            ws_map.pop(str(uid), None)
        else:
            p = Path(workspace_path)
            if not p.is_absolute() or any(part in ('..', '') for part in p.parts[1:]):
                raise ValueError('Workspace path must be a normalized absolute path')
            resolved_root = paths.internal_dir().resolve()
            if p.resolve() == resolved_root or p.resolve().is_relative_to(resolved_root):
                raise PermissionError('Workspace cannot point inside .platform control directory')
            ws_map[str(uid)] = str(p)
        _atomic_write_json(paths.internal_dir() / 'lab-workspaces.json', ws_map, mode=0o600)
    ensure_member_workspace(paths, uid, user.pw_name, force=True)
    return member_workspace_info(paths, uid)


def ensure_member_workspace(
    paths: Paths,
    uid: int | None,
    owner_name: str,
    *,
    force: bool = False,
) -> Path | None:
    """Resolve and initialize (if missing) the submitter's personal workspace (`~/rexp` by default)."""
    import re
    if not owner_name or not re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', owner_name) or owner_name in ('.', '..'):
        raise ValueError(f'Invalid owner_name: {owner_name!r}')
    data = settings(paths) or {}
    if data.get('cloud_container'):
        ws = paths.root / 'users' / owner_name / 'rexp'
        (ws / 'runs').mkdir(parents=True, exist_ok=True)
        _clean_single_tmp_dir(ws / 'tmp', time.time() - 7 * 86400)
        return ws

    ws_map = _load_workspaces(paths)
    configured = ws_map.get(str(uid)) if uid is not None else None
    if not data.get('multi_user') and not configured and not force:
        return None
    if uid is None:
        return None

    import pwd
    user = pwd.getpwuid(uid)
    multi = bool(data.get('multi_user'))
    is_root_daemon = hasattr(os, 'getuid') and os.getuid() == 0
    entry = Path(configured) if configured else (Path(user.pw_dir) / 'rexp')

    if entry.is_symlink():
        link_st = entry.lstat()
        if multi and link_st.st_uid != user.pw_uid:
            raise PermissionError(f'Workspace symlink {entry} is not owned by {user.pw_name}')
        target = entry.resolve()
        if not target.exists():
            raise ValueError(f'Workspace symlink {entry} points to non-existent target {target}; create the target directory first')
        if not target.is_dir():
            raise ValueError(f'Workspace symlink target {target} is not a directory')
        if multi and target.stat().st_uid != user.pw_uid:
            raise PermissionError(f'Workspace symlink target {target} must be owned by {user.pw_name}')
        ws = target
    elif entry.exists():
        st = entry.lstat()
        if not stat.S_ISDIR(st.st_mode):
            raise ValueError(f'Workspace path {entry} exists and is not a directory')
        if multi and st.st_uid not in (user.pw_uid, 0):
            raise PermissionError(f'Workspace directory {entry} belongs to another UID')
        ws = entry
        if multi and is_root_daemon and st.st_uid == 0:
            os.chown(ws, user.pw_uid, user.pw_gid, follow_symlinks=False)
            ws.chmod(0o700)
    else:
        parent = entry.parent
        if not parent.is_dir():
            raise ValueError(f'Parent directory {parent} does not exist for member workspace {entry}')
        entry.mkdir(mode=0o700, exist_ok=True)
        if multi and is_root_daemon:
            os.chown(entry, user.pw_uid, user.pw_gid, follow_symlinks=False)
            entry.chmod(0o700)
        ws = entry

    internal_resolved = paths.internal_dir().resolve()
    ws_resolved = ws.resolve()
    if ws_resolved == internal_resolved or ws_resolved.is_relative_to(internal_resolved):
        raise PermissionError('Workspace cannot reside inside .platform control directory')

    for sub_name in ('runs', 'tmp'):
        sub = ws / sub_name
        if sub.is_symlink():
            raise PermissionError(f'Refusing symlink inside workspace: {sub}')
        created = not sub.exists()
        sub.mkdir(mode=0o700, exist_ok=True)
        if multi and is_root_daemon and (created or sub.lstat().st_uid == 0):
            os.chown(sub, user.pw_uid, user.pw_gid, follow_symlinks=False)
            sub.chmod(0o700)
    _clean_single_tmp_dir(
        ws / 'tmp',
        time.time() - 7 * 86400,
        uid_gid=(user.pw_uid, user.pw_gid) if multi else None,
    )
    return ws


def initialize(paths, socket_path, *, multi_user=False, cloud_container=False):
    if multi_user and cloud_container:
        raise ValueError('Choose either --multi-user (bare-metal Linux UIDs) or --cloud-container (shared rented container), not both')
    if multi_user and (not hasattr(os, 'getuid') or os.getuid() != 0 or not hasattr(socket, 'SO_PEERCRED')):
        raise ValueError('Multi-user node mode requires a Linux root-owned service; experiment processes drop to member accounts')
    existing = settings(paths)
    if existing:
        raise ValueError('Node API already configured. Use token rotate to rotate its credential')
    if multi_user:
        for directory in (paths.root,paths.internal_dir(),paths.runs_dir(),paths.config_dir(),paths.cache_dir()):
            info=directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid!=0 or info.st_mode & 0o022:
                raise ValueError('Lab control directories must be root-owned and not writable by members')
        store = StateStore(paths)
        try:
            if store.list_runs():
                raise ValueError('Create a fresh lab root; existing private runs are not automatically reassigned')
        finally:
            store.close()
        # Lab members can browse runs/<owner>/<project>/<version>/; control/DB stays 0700.
        paths.root.chmod(0o755)
        paths.runs_dir().chmod(0o755)
        paths.config_dir().chmod(0o755)
        paths.cache_dir().chmod(0o755)
        paths.tmp_dir().mkdir(parents=True, exist_ok=True)
        paths.tmp_dir().chmod(0o1777)
        paths.internal_dir().chmod(0o700)
        # Runners read the timezone/node metadata, never the private API token.
        paths.platform_config().chmod(0o644)
    elif cloud_container:
        (paths.root / 'users').mkdir(parents=True, exist_ok=True)
        paths.tmp_dir().mkdir(parents=True, exist_ok=True)
        paths.internal_dir().chmod(0o700)
    token = secrets.token_urlsafe(40)
    data = {'schema_version': 1, 'node_instance_id': str(uuid.uuid4()),
            'socket': str(Path(socket_path).absolute()), 'multi_user': multi_user,
            'cloud_container': bool(cloud_container),
            'token_hash': hashlib.sha256(token.encode()).hexdigest()}
    file = paths.internal_dir() / 'lab-control.json'
    fd = os.open(file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(data, stream)
    return {**{key: value for key, value in data.items() if key != 'token_hash'}, 'token': token}


def rotate_token(paths):
    with control_lock(paths):
        data = settings(paths)
        if not data:
            raise ValueError('Run rexp api init first')
        token = secrets.token_urlsafe(40)
        data['token_hash'] = hashlib.sha256(token.encode()).hexdigest()
        _atomic_write_json(paths.internal_dir() / 'lab-control.json', data, mode=0o600)
        return {'token': token}


def _find_lab_systemd_unit(paths: Paths) -> str | None:
    if not (hasattr(os, 'getuid') and os.getuid() == 0 and Path('/run/systemd/system').is_dir() and shutil.which('systemctl')):
        return None
    sys_dir = Path('/etc/systemd/system')
    if not sys_dir.is_dir():
        return None
    marker = f'Environment=PLATFORM_ROOT={paths.root}'
    for unit_file in sys_dir.glob('*.service'):
        try:
            text = unit_file.read_text(encoding='utf-8', errors='ignore')
        except OSError:
            continue
        if marker in text and 'api serve' in text:
            return unit_file.name
    return None


def scheduler_autostart_info(paths: Paths) -> dict:
    data = settings(paths) or {}
    return {'auto_start': bool(data.get('auto_start_scheduler', False))}


def set_scheduler_autostart(
    paths: Paths,
    enabled: bool,
    *,
    controller: EmbeddedSchedulerController | None = None,
    sync_systemd: bool = True,
) -> dict:
    import subprocess
    flag = bool(enabled)
    with control_lock(paths):
        data = settings(paths)
        if not data:
            raise ValueError('Run rexp api init first')
        data['auto_start_scheduler'] = flag
        _atomic_write_json(paths.internal_dir() / 'lab-control.json', data, mode=0o600)
    boot_unit = None
    if sync_systemd:
        boot_unit = _find_lab_systemd_unit(paths)
        if boot_unit:
            try:
                subprocess.run(
                    ['systemctl', 'enable' if flag else 'disable', boot_unit],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
    if flag and controller is not None and not controller.is_running():
        controller.start()
    return {
        **services.scheduler_info(paths),
        'auto_start': flag,
        'boot_unit': boot_unit,
        'requested': 'autostart',
    }


def authenticate(paths, token):
    data = settings(paths)
    return bool(data and token and secrets.compare_digest(hashlib.sha256(token.encode()).hexdigest(), data['token_hash']))


def account(username):
    import pwd
    try:
        user = pwd.getpwnam(username)
    except KeyError as exc:
        raise ValueError('System account does not exist') from exc
    if user.pw_uid == 0:
        raise ValueError('Root cannot be registered as an experiment member')
    return {'username': user.pw_name, 'uid': user.pw_uid, 'gid': user.pw_gid}


def owned_run(paths, run_id, uid=None):
    store=StateStore(paths)
    try: run=store.get_run(run_id)
    finally: store.close()
    if not run:
        raise FileNotFoundError('Run not found')
    if uid is not None:
        import pwd
        if run.get('owner_uid') != uid or run.get('owner_name') != pwd.getpwuid(uid).pw_name:
            raise PermissionError('You can only view or manage your own experiments')
    return run


def set_priority(paths, run_id, priority):
    if type(priority) is not int or not -100 <= priority <= 100:
        raise ValueError('priority must be an integer between -100 and 100')
    owned_run(paths, run_id)
    store = StateStore(paths)
    try:
        store.update_run(run_id, priority=priority)
    finally:
        store.close()
    return {'run_id': run_id, 'priority': priority, 'effective': 'next_dispatch'}


def manage_run(paths, run_id, action, body, uid=None):
    owned_run(paths, run_id, uid)
    if action in ('cancel', 'clean') and body.get('confirmRunId') != run_id:
        raise ValueError('Confirm the target run ID before this operation')
    if action == 'priority':
        if uid is not None:
            raise PermissionError('Priority is managed only through the Web administrator API')
        return set_priority(paths, run_id, body.get('priority'))
    if action == 'clean':
        return services.clean_run(paths, run_id, confirm=True)
    if action == 'pause':
        return services.pause_run(paths, run_id)
    if action == 'yield':
        raise ValueError('Select the waiting experiment in the Web administrator queue to request a priority run')
    if action == 'resume':
        return services.resume_run(paths, run_id)
    if action == 'cancel':
        return services.cancel_run(paths, run_id)
    if action == 'retry':
        # A retry retains the submitter, snapshot and centrally assigned priority.
        with control_lock(paths):
            return services.retry_run(paths, run_id)
    raise ValueError('Unsupported run action')


def member_run(run):
    # Older queue entries can contain another experiment's ID in the device wait text.
    result = {key: value for key, value in run.items() if key != 'yield_target'}
    reason = result.get('wait_reason')
    if reason and reason.startswith('need ') and '; reserved by ' in reason:
        prefix, rest = reason.split('; reserved by ', 1)
        external_part = None
        if '; externally occupied: ' in rest:
            rest, external_part = rest.split('; externally occupied: ', 1)
        result['wait_reason'] = prefix
        if 'higher-ranked queue reservations' in rest:
            result['wait_reason'] += '; higher-ranked queue reservations'
        if external_part:
            result['wait_reason'] += f'; externally occupied: {external_part}'
    return result


def resume_yielded(paths, *, active_target=None):
    store = StateStore(paths)
    resumed = False
    try:
        for run in store.yielded_runs():
            if active_target and run.get('yield_target') == active_target:
                continue
            try:
                services.resume_run(paths, run['run_id'])
            except (OSError, ValueError, TimeoutExpired):
                continue  # A live runner/checkpoint can still be settling.
            resumed = True
        return resumed
    finally:
        store.close()


def execution_options(paths, run, env):
    data = settings(paths)
    if not data:
        return {}
    import pwd
    if data.get('cloud_container'):
        cur_uid = os.getuid()
        user = pwd.getpwuid(cur_uid)
        token = secrets.token_urlsafe(40)
        store = StateStore(paths)
        try:
            store._execute('INSERT OR REPLACE INTO lab_workers(run_id,token_hash,uid) VALUES(?,?,?)',
                           (run['run_id'], hashlib.sha256(token.encode()).hexdigest(), cur_uid))
        finally:
            store.close()
        backend = env.get("REXP_ACCELERATOR_BACKEND")
        for key in list(env):
            if key.startswith(('REXP_', 'HANDFREE_', 'PYTHON')) or key in ('LD_PRELOAD', 'BASH_ENV', 'ENV'):
                env.pop(key, None)
        from rexp.server.scheduler import runner_import_root
        env.update(REXP_LAB_WORKER_SOCKET=data['socket'], REXP_LAB_WORKER_TOKEN=token,
                   REXP_PLATFORM_ROOT=str(paths.root), HOME=user.pw_dir, USER=user.pw_name, LOGNAME=user.pw_name,
                   PYTHONPATH=str(runner_import_root(paths, str(Path(__file__).resolve().parents[2]))))
        if backend:
            env["REXP_ACCELERATOR_BACKEND"] = backend
        return {}
    if run.get('owner_uid') is None:
        return {}
    user = pwd.getpwuid(run['owner_uid'])
    if data['multi_user'] and (os.getuid() != 0 or user.pw_uid == 0):
        raise PermissionError('Multi-user execution requires the trusted Linux service and a non-root member UID')
    token = secrets.token_urlsafe(40)
    store = StateStore(paths)
    try:
        store._execute('INSERT OR REPLACE INTO lab_workers(run_id,token_hash,uid) VALUES(?,?,?)',
                       (run['run_id'], hashlib.sha256(token.encode()).hexdigest(), user.pw_uid))
    finally:
        store.close()
    # Do not inherit controller credentials, Python hooks or a service HOME.
    backend = env.get("REXP_ACCELERATOR_BACKEND")
    for key in list(env):
        if key.startswith(('REXP_', 'HANDFREE_', 'PYTHON')) or key in ('LD_PRELOAD', 'BASH_ENV', 'ENV'):
            env.pop(key, None)
    from rexp.server.scheduler import runner_import_root
    env.update(REXP_LAB_WORKER_SOCKET=data['socket'], REXP_LAB_WORKER_TOKEN=token,
               REXP_PLATFORM_ROOT=str(paths.root), HOME=user.pw_dir, USER=user.pw_name, LOGNAME=user.pw_name,
               PYTHONPATH=str(runner_import_root(paths, str(Path(__file__).resolve().parents[2]))))
    if backend:
        env["REXP_ACCELERATOR_BACKEND"] = backend
    if not data['multi_user']:
        return {}
    directory = paths.run_dir_for(run)
    _ensure_run_ancestors_accessible(paths, directory, user.pw_uid, user.pw_gid)
    prepare_ownership(directory, user.pw_uid, user.pw_gid)
    groups = os.getgrouplist(user.pw_name, user.pw_gid)
    return {'user': user.pw_uid, 'group': user.pw_gid, 'extra_groups': groups, 'umask': 0o077}


def _ensure_run_ancestors_accessible(paths: Paths, directory: Path, uid: int | None = None, gid: int | None = None) -> None:
    runs_root = paths.runs_dir().resolve()
    dir_resolved = directory.resolve()
    if dir_resolved.is_relative_to(runs_root):
        cur = dir_resolved.parent
        while cur != runs_root and cur.is_relative_to(runs_root):
            try:
                cur.chmod(0o755)
            except OSError:
                pass
            cur = cur.parent
        return
    # Run resides inside a member workspace (<ws>/runs/<project>/<version>/<run_id>): chown root-created intermediate dirs to member.
    if uid is not None and gid is not None and hasattr(os, 'chown') and os.getuid() == 0:
        cur = dir_resolved.parent
        for _ in range(3):
            if not cur.is_dir() or cur.is_symlink():
                break
            try:
                if cur.lstat().st_uid == 0:
                    os.chown(cur, uid, gid, follow_symlinks=False)
                    cur.chmod(0o700)
            except OSError:
                pass
            if cur.name == 'runs':
                break
            cur = cur.parent


def prepare_ownership(directory,uid,gid):
    # Only touch new service-owned objects, through non-following directory FDs.
    # The run container remains root-owned; members own its output subdirectories.
    def visit(fd):
        for name in os.listdir(fd):
            try:
                child=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=fd)
            except (FileNotFoundError,OSError):
                continue
            try:
                info=os.fstat(child)
                if info.st_uid!=0: continue
                if stat.S_ISDIR(info.st_mode):
                    visit(child)
                    os.fchmod(child,0o700)
                elif not stat.S_ISREG(info.st_mode) or info.st_nlink!=1:
                    continue
                os.fchown(child,uid,gid)
            finally:
                os.close(child)
    fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        visit(fd)
        os.fchmod(fd,0o711)
    finally:
        os.close(fd)


def worker_call(paths, uid, value, peer_pid=None):
    store = StateStore(paths)
    try:
        digest = hashlib.sha256(str(value.get('token', '')).encode()).hexdigest()
        rows = store._query('SELECT run_id,uid FROM lab_workers WHERE token_hash=?', (digest,))
        if not rows or rows[0]['uid'] != uid:
            raise PermissionError('Invalid run capability')
        run_id = rows[0]['run_id']
        args, kwargs, method = value.get('args', []), value.get('kwargs', {}), value.get('method')
        if method == 'get_run' and args == [run_id] and not kwargs:
            return store.get_run(run_id)
        if method == 'update_run' and args == [run_id]:
            allowed = {'progress','heartbeat_at','checkpoint_meta','status','finished_at','exit_code','error_message'}
            if set(kwargs) - allowed or kwargs.get('status', 'RUNNING') not in {'RUNNING','PAUSED','COMPLETED','FAILED','CANCELLED'}:
                raise PermissionError('Worker cannot change allocation, owner or priority')
            current = store.get_run(run_id)
            if current['status'] not in ('RUNNING','PAUSING'):
                kwargs.pop('status', None)
            return store.update_run(run_id, **kwargs)
        if method == 'get_node' and len(args) == 1 and not kwargs:
            return store.get_node(args[0])
        if method == 'request_trial' and len(args) == 6 and args[1] == run_id and not kwargs:
            run = store.get_run(run_id)
            if peer_pid is None or args[3]!=peer_pid:
                raise PermissionError('Trial PID must match the authenticated socket peer')
            if run['status'] != 'RUNNING' or args[4] != run['pid']:
                raise PermissionError('Trial controller is not active')
            from rexp.core.schemas import ExperimentConfig
            cfg = ExperimentConfig.from_yaml_text(run['config_snapshot'])
            expected = {**cfg.resources.model_dump(mode='json'), 'gpu_count': cfg.tune.gpus_per_trial,
                        'cpu_cores': cfg.tune.cpus_per_trial, 'ram_gb': cfg.tune.ram_gb_per_trial}
            if args[5] != expected:
                raise PermissionError('Trial resources must match the submitted configuration')
            existing = store.get_trial_lease(args[0])
            if existing and existing['run_id'] != run_id:
                raise PermissionError('Lease belongs to another run')
            return store.request_trial(*args)
        if method in ('get_trial_lease', 'update_trial_lease') and len(args) == 1:
            lease = store.get_trial_lease(args[0])
            if not lease or lease['run_id'] != run_id:
                raise PermissionError('Lease belongs to another run')
            if method == 'get_trial_lease' and not kwargs:
                return lease
            if kwargs == {'status': 'RELEASING'}:
                return store.update_trial_lease(args[0], **kwargs)
        raise PermissionError('Worker method is not permitted')
    finally:
        store.close()


def _decode_submitted_sources(value: dict) -> dict[str, bytes]:
    from rexp.server.lab_client import MAX_SOURCE_FILE_BYTES, MAX_SOURCE_TOTAL_BYTES, _WEIGHT_SUFFIXES

    def _validate_rel(name: str) -> Path:
        relative = Path(name)
        if (
            not name
            or relative.as_posix() != name
            or relative.is_absolute()
            or any(p in ('.', '..') for p in relative.parts)
            or '\\' in name
            or '\0' in name
        ):
            raise ValueError('Invalid source path')
        suffix = relative.suffix.lower()
        if suffix in _WEIGHT_SUFFIXES:
            raise ValueError(f'Model weight/checkpoint files are not allowed in source snapshots ({name})')
        return relative

    decoded: dict[str, bytes] = {}
    total = 0

    if value.get('archive_tar_gz'):
        raw_archive = base64.b64decode(value['archive_tar_gz'], validate=True)
        if len(raw_archive) > MAX_SOURCE_TOTAL_BYTES:
            raise ValueError('Compressed source archive is too large')
        with tarfile.open(fileobj=io.BytesIO(raw_archive), mode='r:gz') as archive:
            for member in archive.getmembers():
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f'Symlinks and special files are not allowed in source archives: {member.name}')
                norm_name = member.name.lstrip('./')
                rel = _validate_rel(norm_name)
                if rel.suffix.lower() == '.bin' and member.size > 2 * 1024 * 1024:
                    raise ValueError(f'Binary weight file is not allowed in source snapshots ({norm_name})')
                if member.size > MAX_SOURCE_FILE_BYTES:
                    raise ValueError(f'Individual source exceeds 32 MiB: {norm_name}')
                total += member.size
                if len(decoded) >= 4000 or total > MAX_SOURCE_TOTAL_BYTES:
                    raise ValueError('Source snapshot exceeds 64 MiB or 4000 files')
                extracted = archive.extractfile(member)
                blob = extracted.read(MAX_SOURCE_FILE_BYTES + 1) if extracted else b''
                if len(blob) != member.size:
                    raise ValueError('Corrupt tar archive entry size')
                decoded[norm_name] = blob
    else:
        files = value.get('files', {})
        if not isinstance(files, dict) or len(files) > 4000:
            raise ValueError('Invalid source snapshot')
        for name, content in files.items():
            rel = _validate_rel(name)
            blob = base64.b64decode(content, validate=True)
            if rel.suffix.lower() == '.bin' and len(blob) > 2 * 1024 * 1024:
                raise ValueError(f'Binary weight file is not allowed in source snapshots ({name})')
            if len(blob) > MAX_SOURCE_FILE_BYTES:
                raise ValueError('Individual source exceeds 32 MiB')
            total += len(blob)
            if total > MAX_SOURCE_TOTAL_BYTES:
                raise ValueError('Source snapshot is too large (max 64 MiB)')
            decoded[name] = blob

    if any(any(other.startswith(name + '/') for other in decoded) for name in decoded):
        raise ValueError('Source file/directory collision')
    return decoded


def submit_sources(paths, uid, value, *, logical_owner: str | None = None):
    import pwd
    import re
    from rexp.core.schemas import ExperimentConfig
    from rexp.server.tuning import initialize_search
    data = settings(paths)
    cloud = bool(data and data.get('cloud_container'))
    user = pwd.getpwuid(uid)
    if data['multi_user'] and uid == 0:
        raise PermissionError('Submit through a member SSH account, not root')
    if cloud:
        owner_name = (logical_owner or value.get('owner_name') or user.pw_name).strip()
        if not re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', owner_name):
            raise ValueError('Invalid owner_name for cloud container submission')
        record_uid = None
    else:
        owner_name = user.pw_name
        record_uid = uid
    project = value.get('project', '')
    version = value.get('version') or 'v1'
    paths.project_dir(project, version)  # Validate project and version labels.
    cfg = ExperimentConfig.from_yaml_text(value['config'])
    cfg.require_submission_metadata()
    owner = environment_owner(paths, cfg.environment or 'default')
    if owner is not None and not cloud and owner != uid:
        raise PermissionError('This environment belongs to another member')
    decoded = _decode_submitted_sources(value)
    if ('experiment/trainable.py' if cfg.tune else 'experiment/experiment.py') not in decoded:
        raise ValueError('Missing experiment entry')
    with control_lock(paths):
        store = StateStore(paths)
        try:
            ws = ensure_member_workspace(paths, uid, owner_name)
            run_id = store.next_run_id(project, version)
            source = paths.internal_dir() / 'sources' / run_id
            source.mkdir(parents=True, exist_ok=False, mode=0o755)
            source.parent.chmod(0o700)
            try:
                for name, blob in decoded.items():
                    target = source / name
                    target.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
                    target.write_bytes(blob); target.chmod(0o444)
                if ws is not None:
                    run_dir = ws / 'runs' / project / version / run_id
                    explicit_run_dir = str(run_dir)
                else:
                    run_dir = paths.run_dir(project, version, run_id, owner_name=owner_name)
                    explicit_run_dir = None
                rec = {'run_id': run_id, 'project': project, 'version': version, 'owner_uid': record_uid,
                       'owner_name': owner_name, 'priority': 0,
                       'run_dir': explicit_run_dir,
                       'source_directory': str(run_dir / 'metadata' / 'source'),
                       'description': cfg.description, 'experiment_name': cfg.name, 'config_snapshot': cfg.to_yaml_text(),
                       'run_kind': 'tune' if cfg.tune else 'experiment', 'status': 'PENDING',
                       'target_node':cfg.target.node,'seed':cfg.seed,'environment': cfg.environment, 'resources': json.dumps(cfg.resources.model_dump(mode='json')),
                       'submitted_at': now_iso(), 'total_samples': cfg.tune.trial_count if cfg.tune else cfg.total_samples,
                       'research_topic': cfg.research_topic, 'study': cfg.study, 'stage': cfg.stage}
                create_run_dirs(paths, project, version, run_id, owner_name=owner_name, run_dir=explicit_run_dir)
                shutil.copytree(source, rec['source_directory'])
                if cfg.tune:
                    initialize_search(paths, rec, cfg, _delegated=True)
                if data['multi_user']:
                    _ensure_run_ancestors_accessible(paths, run_dir, user.pw_uid, user.pw_gid)
                    prepare_ownership(run_dir, user.pw_uid, user.pw_gid)
                store.add_run(rec)
                return rec
            except Exception:
                shutil.rmtree(source)
                raise
        finally:
            store.close()


def _disk_stats(target: Path, min_free_gb: float = 0.0) -> dict | None:
    try:
        target_check = target if target.exists() else target.parent
        usage = shutil.disk_usage(target_check)
    except OSError:
        return None
    total_gb = round(usage.total / (1024 ** 3), 2)
    used_gb = round(usage.used / (1024 ** 3), 2)
    free_gb = round(usage.free / (1024 ** 3), 2)
    used_pct = round((usage.used / usage.total) * 100.0, 1) if usage.total > 0 else 0.0
    return {
        'total_gb': total_gb,
        'used_gb': used_gb,
        'free_gb': free_gb,
        'used_percent': used_pct,
        'min_free_gb': min_free_gb,
        'low_space': bool(min_free_gb > 0 and free_gb < min_free_gb),
    }


def _dir_regular_bytes(directory: Path) -> int:
    total = 0
    if not directory.is_dir() or directory.is_symlink():
        return 0
    for root_dir, _, filenames in os.walk(directory, followlinks=False):
        p = Path(root_dir)
        for fname in filenames:
            try:
                st = (p / fname).lstat()
                if stat.S_ISREG(st.st_mode):
                    total += st.st_size
            except OSError:
                continue
    return total


def _user_runs_usage(paths: Paths) -> list[dict]:
    by_owner: dict[str, dict] = {}
    counted_run_dirs: set[Path] = set()

    if paths.state_db().is_file():
        store = StateStore(paths)
        try:
            for r in store.list_runs():
                owner = r.get('owner_name')
                if not owner:
                    continue
                rd = paths.run_dir_for(r)
                try:
                    rd_key = rd.resolve()
                except OSError:
                    continue
                if rd_key in counted_run_dirs:
                    continue
                counted_run_dirs.add(rd_key)
                size = _dir_regular_bytes(rd)
                bucket = by_owner.setdefault(owner, {'owner': owner, 'bytes': 0, 'runs': 0})
                bucket['bytes'] += size
                bucket['runs'] += 1
        except Exception:
            pass
        finally:
            store.close()

    runs_dir = paths.runs_dir()
    if runs_dir.is_dir():
        try:
            children = sorted(d for d in runs_dir.iterdir() if d.is_dir() and not d.is_symlink())
        except OSError:
            children = []
        for child in children:
            if child.name in by_owner:
                continue
            total_bytes = 0
            run_count = 0
            for root_dir, _, filenames in os.walk(child, followlinks=False):
                p = Path(root_dir)
                if p.name.startswith('run_') and p.parent != runs_dir:
                    run_count += 1
                for fname in filenames:
                    try:
                        st = (p / fname).lstat()
                        if stat.S_ISREG(st.st_mode):
                            total_bytes += st.st_size
                    except OSError:
                        continue
            if total_bytes > 0 or run_count > 0:
                by_owner[child.name] = {'owner': child.name, 'bytes': total_bytes, 'runs': run_count}

    result = [
        {**item, 'used_gb': round(item['bytes'] / (1024 ** 3), 3)}
        for item in by_owner.values()
        if item['bytes'] > 0 or item['runs'] > 0
    ]
    result.sort(key=lambda item: item['bytes'], reverse=True)
    return result


def storage_info(paths: Paths, *, include_user_usage: bool = False) -> dict:
    from rexp.core.config import load_nodes_config

    cfg = load_nodes_config(paths)
    min_free = float(getattr(cfg, 'min_free_disk_gb', 5.0) or 0.0)
    shared = []
    for name, path in sorted(cfg.shared_roots.items()):
        p = Path(path)
        exists = p.is_dir()
        shared.append({
            'name': name,
            'path': path,
            'exists': exists,
            'disk': _disk_stats(p) if exists else None,
        })
    info = {
        'local_root': str(paths.root),
        'models_dir': str(paths.models_dir()),
        'datasets_dir': str(paths.datasets_dir()),
        'disk': _disk_stats(paths.root, min_free_gb=min_free),
        'shared_roots': shared,
    }
    if include_user_usage:
        info['user_usage'] = _user_runs_usage(paths)
    return info


def environments_summary(paths: Paths) -> list[dict]:
    from rexp.core.config import load_nodes_config

    cfg = load_nodes_config(paths)
    owners_file = paths.internal_dir() / 'lab-environments.json'
    owners = json.loads(owners_file.read_text()) if owners_file.exists() else {}
    return [
        {
            'name': name,
            'owner_uid': owners.get(name),
            'description': env.description or '',
        }
        for name, env in sorted(cfg.environments.items())
    ]


def set_shared_root(paths: Paths, name: str, path: str) -> dict:
    import re
    from rexp.core.config import load_nodes_config, save_nodes_config

    if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}', name):
        raise ValueError('Shared storage name must match [A-Za-z0-9_-]{1,60}')
    resolved = Path(path)
    if not resolved.is_absolute():
        raise ValueError('Shared storage path must be an absolute path')
    with control_lock(paths):
        cfg = load_nodes_config(paths)
        cfg.shared_roots[name] = str(resolved)
        save_nodes_config(paths, cfg)
    return storage_info(paths)


def remove_shared_root(paths: Paths, name: str) -> dict:
    from rexp.core.config import load_nodes_config, save_nodes_config

    with control_lock(paths):
        cfg = load_nodes_config(paths)
        if name not in cfg.shared_roots:
            raise FileNotFoundError(f'Shared storage root {name!r} is not configured')
        del cfg.shared_roots[name]
        save_nodes_config(paths, cfg)
    return storage_info(paths)


def local_call(paths, uid, value, peer_pid=None):
    if not isinstance(value,dict): raise ValueError('Request must be an object')
    operation = value.get('operation')
    if operation == 'worker':
        return worker_call(paths, uid, value, peer_pid)
    if operation == 'identity':
        import pwd
        return {**account(pwd.getpwuid(uid).pw_name), 'node_instance_id': settings(paths)['node_instance_id']}
    if operation == 'environment':
        return register_environment(paths, uid, value)
    if operation == 'submit':
        return submit_sources(paths, uid, value)
    if operation == 'facts':
        from rexp.core.config import load_nodes_config
        cfg=load_nodes_config(paths)
        return {'node_instance_id':settings(paths)['node_instance_id'],'node':services.node_info(paths),
                'scheduler':services.scheduler_info(paths),
                'storage':storage_info(paths),
                'workspace':member_workspace_info(paths, uid),
                'environments':[{**env.model_dump(mode='json'),'name':name} for name,env in cfg.environments.items()
                                if environment_owner(paths,name) in (None,uid)]}
    if operation == 'workspace':
        if 'path' in value:
            return set_member_workspace(paths, uid, value.get('path'))
        return member_workspace_info(paths, uid)
    if operation == 'resources':
        from rexp.server.resource_snapshot import resource_snapshot
        return resource_snapshot()
    if operation == 'assets':
        return {
            'models': services.list_models(paths),
            'datasets': services.list_datasets(paths),
            'storage': storage_info(paths),
        }
    if operation == 'queue':
        import pwd
        from rexp.server import lab_queue
        store = StateStore(paths)
        try:
            return lab_queue.queue_page(
                store,
                page=value.get('page', 1),
                page_size=value.get('page_size', 30),
                owner_uid=uid,
                owner_name=pwd.getpwuid(uid).pw_name,
            )
        finally:
            store.close()
    if operation == 'tune':
        import pwd
        from rexp.server import tune_queries, tuning
        run_id = value.get('run_id')
        if run_id:
            owned_run(paths, run_id, uid)
            return member_run(tune_queries.summary(paths, run_id))
        return tuning.search_list(paths, owner_uid=uid, owner_name=pwd.getpwuid(uid).pw_name)
    if operation in ('logs', 'results', 'read_file', 'evaluate', 'analyze'):
        run_id = value.get('run_id', '')
        owned_run(paths, run_id, uid)
        if operation == 'logs':
            return services.run_logs(paths, run_id, value.get('lines', 100))
        if operation == 'results':
            return services.run_results(paths, run_id)
        if operation == 'read_file':
            return services.run_read_file(paths, run_id, value.get('path', ''), max_bytes=value.get('max_bytes', 262144))
        if operation == 'evaluate':
            return services.eval_run(paths, run_id, value.get('script'))
        return services.analyze_run(paths, run_id, value.get('script'))
    if operation == 'runs':
        store = StateStore(paths)
        try:
            import pwd
            result = store.run_page(page=value.get('page', 1), owner_uid=uid, owner_name=pwd.getpwuid(uid).pw_name)
            return {**result, 'runs': [member_run(run) for run in result['runs']]}
        finally:
            store.close()
    if operation == 'run':
        run_id = value.get('run_id', '')
        owned_run(paths, run_id, uid)
        if value.get('action'):
            return member_run(manage_run(paths, run_id, value['action'], value.get('body', {}), uid))
        return member_run(services.get_run(paths, run_id))
    raise PermissionError('This operation is not available over the SSH/member interface')


def start_broker(paths):
    data = settings(paths)
    sock = Path(data['socket'])
    sock.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
    if sock.exists():
        # Never unlink a live broker (or an arbitrary user file).
        if not stat.S_ISSOCK(sock.lstat().st_mode):
            raise ValueError('Broker path is not a socket')
        with socket.socket(socket.AF_UNIX) as probe:
            try:
                probe.connect(str(sock))
            except ConnectionRefusedError:
                sock.unlink()
            else:
                raise ValueError('Node broker is already running')
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(120)
            if hasattr(socket, 'SO_PEERCRED'):
                peer_pid, uid, _ = struct.unpack('3i', self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            else:
                import ctypes
                uid_value, gid_value = ctypes.c_uint(), ctypes.c_uint()
                if ctypes.CDLL(None).getpeereid(self.connection.fileno(), ctypes.byref(uid_value), ctypes.byref(gid_value)) != 0:
                    raise PermissionError('Cannot determine socket peer identity')
                uid = uid_value.value
                try:peer_pid=struct.unpack('i',self.connection.getsockopt(0,2,4))[0]  # macOS LOCAL_PEERPID
                except OSError:peer_pid=None
            try:
                raw = self.rfile.readline(80 * 1024 * 1024 + 1)
                if not raw.endswith(b'\n') or len(raw) > 80 * 1024 * 1024:
                    raise ValueError('Invalid or oversized request')
                result = {'ok': True, 'data': local_call(paths, uid, json.loads(raw), peer_pid)}
            except Exception as exc:
                result = {'ok': False, 'error': str(exc)}
            self.wfile.write(json.dumps(result, ensure_ascii=False).encode() + b'\n')
    class Broker(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True
    broker = Broker(str(sock), Handler)
    sock.chmod(0o666)  # Peer UID, not socket secrecy, determines permission.
    threading.Thread(target=broker.serve_forever, daemon=True).start()
    return broker


def environment_owner(paths, name):
    file = paths.internal_dir() / 'lab-environments.json'
    return (json.loads(file.read_text()) if file.exists() else {}).get(name)


def probe_options(paths, name):
    data = settings(paths)
    uid = environment_owner(paths, name) if data else None
    if not data or not data['multi_user'] or uid is None:
        return {}
    import pwd
    user = pwd.getpwuid(uid)
    from rexp.core.accelerators import accelerator_runtime_environment
    env=accelerator_runtime_environment()
    for key in list(env):
        if key.startswith(('REXP_','HANDFREE_','PYTHON')) or key in ('LD_PRELOAD','BASH_ENV','ENV'):env.pop(key,None)
    env.update(HOME=user.pw_dir,USER=user.pw_name,LOGNAME=user.pw_name)
    return {'user':uid,'group':user.pw_gid,'extra_groups':os.getgrouplist(user.pw_name,user.pw_gid),'env':env,'cwd':'/','umask':0o077}


def register_environment(paths, uid, value):
    from rexp.core.config import load_nodes_config, save_nodes_config
    from rexp.core.schemas import NodeEnvironment
    import re
    name = value.get('name','')
    python = value.get('python','')
    if not re.fullmatch('[A-Za-z0-9_-]{1,60}',name) or not Path(python).is_absolute():
        raise ValueError('Use a simple environment name and an absolute Python path')
    scoped_name = f'u{uid}_{name}'
    with control_lock(paths):
        cfg = load_nodes_config(paths)
        cfg.environments[scoped_name] = NodeEnvironment(name=scoped_name, python=python, description=value.get('description', ''))
        file = paths.internal_dir() / 'lab-environments.json'
        owners = json.loads(file.read_text()) if file.exists() else {}
        owners[scoped_name] = uid
        _atomic_write_json(file, owners, mode=0o600)
        save_nodes_config(paths, cfg)
    return {'name': scoped_name, 'owner_uid': uid, 'python': python}


def register_shared_environment(paths, name: str, python: str, description: str = ''):
    """Register a node-wide shared environment (owner_uid=None) usable by all members."""
    from rexp.core.config import load_nodes_config, save_nodes_config
    from rexp.core.schemas import NodeEnvironment
    import re

    if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}', name) or re.fullmatch(r'u\d+_.*', name):
        raise ValueError('Shared environment name must match [A-Za-z0-9_-]{1,60} without u<UID>_ prefix')
    if not Path(python).is_absolute():
        raise ValueError('Use an absolute Python executable path')
    with control_lock(paths):
        cfg = load_nodes_config(paths)
        cfg.environments[name] = NodeEnvironment(name=name, python=python, description=description)
        file = paths.internal_dir() / 'lab-environments.json'
        owners = json.loads(file.read_text()) if file.exists() else {}
        owners.pop(name, None)
        _atomic_write_json(file, owners, mode=0o600)
        save_nodes_config(paths, cfg)
    return {'name': name, 'owner_uid': None, 'shared': True, 'python': python, 'description': description}


def promote_environment(paths, source_name: str, *, shared_name: str | None = None, description: str | None = None):
    """Promote a member's tested environment (e.g. u1000_llada) to a shared lab environment."""
    from rexp.core.config import load_nodes_config, save_nodes_config
    from rexp.core.schemas import NodeEnvironment
    import re

    with control_lock(paths):
        cfg = load_nodes_config(paths)
        src = cfg.environments.get(source_name)
        if not src:
            raise FileNotFoundError(f'Source environment {source_name!r} is not registered')
        if not src.python:
            raise ValueError('Source environment must have an explicit Python executable path')
        target = shared_name or re.sub(r'^u\d+_', '', source_name)
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}', target) or re.fullmatch(r'u\d+_.*', target):
            raise ValueError('Target shared environment name must match [A-Za-z0-9_-]{1,60} without u<UID>_ prefix')
        desc = description if description is not None else (src.description or '')
        cfg.environments[target] = NodeEnvironment(name=target, python=src.python, description=desc)
        file = paths.internal_dir() / 'lab-environments.json'
        owners = json.loads(file.read_text()) if file.exists() else {}
        owners.pop(target, None)
        _atomic_write_json(file, owners, mode=0o600)
        save_nodes_config(paths, cfg)
    return {'name': target, 'source': source_name, 'owner_uid': None, 'shared': True, 'python': src.python, 'description': desc}


def prepare_retry_snapshot(paths, old, new_id, record):
    data = settings(paths)
    if not data:
        return
    cloud = bool(data.get('cloud_container'))
    if old.get('owner_uid') is None and not (cloud and old.get('owner_name')):
        return
    original = paths.internal_dir() / 'sources' / old['run_id']
    if not original.is_dir():
        raise ValueError('Protected source snapshot is missing; resubmit from your SSH workspace')
    source = paths.internal_dir() / 'sources' / new_id
    shutil.copytree(original, source)
    ws = ensure_member_workspace(paths, old.get('owner_uid') if not cloud else os.getuid(), old.get('owner_name') or 'user')
    if ws is not None:
        explicit_run_dir = str(ws / 'runs' / old['project'] / old['version'] / new_id)
    else:
        explicit_run_dir = None
    directory = create_run_dirs(
        paths, old['project'], old['version'], new_id,
        owner_name=old.get('owner_name'),
        run_dir=explicit_run_dir,
    )
    target = directory / 'metadata' / 'source'
    shutil.copytree(source, target)
    if data['multi_user']:
        import pwd
        user = pwd.getpwuid(old['owner_uid'])
        _ensure_run_ancestors_accessible(paths, directory, user.pw_uid, user.pw_gid)
        prepare_ownership(directory, user.pw_uid, user.pw_gid)
    record.update(source_directory=str(target), run_dir=explicit_run_dir, yield_resume=0)


class EmbeddedSchedulerController:
    """Runs the node scheduler inside the node daemon process."""

    def __init__(self, paths: Paths):
        self.paths = paths
        self._lock = threading.Lock()
        self._scheduler = None
        self._store = None

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._scheduler and self._scheduler._thread and self._scheduler._thread.is_alive())

    def start(self) -> dict:
        from rexp.server.scheduler import Scheduler

        with self._lock:
            if self._scheduler and self._scheduler._thread and self._scheduler._thread.is_alive():
                return {**services.scheduler_info(self.paths), 'mode': 'embedded'}
            if self._store is not None:
                try:
                    self._store.close()
                except Exception:
                    pass
                self._store = None
                self._scheduler = None
            state = services.scheduler_info(self.paths)
            if state['alive'] and state.get('status') != 'OFF':
                return state
            store = StateStore(self.paths)
            scheduler = Scheduler(self.paths, store, resume_interrupted=True)
            try:
                scheduler.start()
            except Exception:
                store.close()
                raise
            self._store = store
            self._scheduler = scheduler
            return {
                'requested': 'start',
                'pid': os.getpid(),
                'mode': 'embedded',
                'message': '已在节点守护进程内启动本机调度器；手动暂停的实验保持暂停。',
            }

    def stop(self, confirm_node_id: str | None) -> dict:
        if confirm_node_id != settings(self.paths)['node_instance_id']:
            raise ValueError('Confirm the node instance before stopping its scheduler')
        state = services.scheduler_info(self.paths)
        with self._lock:
            running_embedded = bool(self._scheduler and self._scheduler._thread and self._scheduler._thread.is_alive())
            if running_embedded:
                self._scheduler._stop_flag.set()
                self.paths.stop_request().write_text(now_iso())
            elif state['alive']:
                self.paths.stop_request().write_text(now_iso())
        return {
            **state,
            'requested': 'stop',
            'mode': 'embedded' if running_embedded else 'external',
            'message': '节点将请求实验保存检查点；超时后仍未退出的进程可能被终止。',
        }

    def shutdown(self, timeout: float = 30.0) -> None:
        with self._lock:
            scheduler, store = self._scheduler, self._store
            self._scheduler, self._store = None, None
        if scheduler is not None:
            try:
                scheduler.stop(timeout=timeout)
            except Exception:
                pass
        if store is not None and not (scheduler and scheduler._thread and scheduler._thread.is_alive()):
            try:
                store.close()
            except Exception:
                pass


def manage_scheduler(paths, body, controller: EmbeddedSchedulerController | None = None):
    action = body.get('action')
    if action == 'autostart':
        if 'enabled' not in body:
            raise ValueError('enabled boolean is required for autostart action')
        return set_scheduler_autostart(paths, bool(body.get('enabled')), controller=controller)
    if controller is not None:
        if action == 'start':
            return controller.start()
        if action == 'stop':
            return controller.stop(body.get('confirmNodeId'))
        raise ValueError('action must be start, stop, or autostart')
    state = services.scheduler_info(paths)
    if action == 'stop':
        if body.get('confirmNodeId') != settings(paths)['node_instance_id']:
            raise ValueError('Confirm the node instance before stopping its scheduler')
        if state['alive']:
            paths.stop_request().write_text(now_iso())
        return {**state, 'requested': 'stop', 'message': '节点将请求实验保存检查点；超时后仍未退出的进程可能被终止。'}
    if action == 'start':
        if state['alive']:
            return state
        import subprocess
        import sys
        from rexp.core.accelerators import accelerator_runtime_environment
        env = accelerator_runtime_environment()
        env['PLATFORM_ROOT'] = str(paths.root)
        for key in ('REXP_LAB_WORKER_SOCKET', 'REXP_LAB_WORKER_TOKEN'):
            env.pop(key, None)
        with (paths.internal_dir() / 'scheduler-api.log').open('ab') as log:
            child = subprocess.Popen([sys.executable, '-m', 'rexp', 'start', '--foreground', '--resume-interrupted'],
                                     env=env, stdout=log, stderr=log, start_new_session=True)
        return {'requested': 'start', 'pid': child.pid, 'message': '已请求启动本机调度器；手动暂停的实验保持暂停。'}
    raise ValueError('action must be start or stop')
