"""Per-root environment management shared by init and explicit environment creation."""
from __future__ import annotations

import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import urllib.request

from rexp.core.conda import find_conda_exe
from rexp.core.config import load_nodes_config, save_nodes_config
from rexp.core.schemas import EnvironmentManager, NodeEnvironment

ANALYSIS_PACKAGES = ["pyyaml>=6", "pydantic>=2", "packaging>=24", "numpy"]


def find_uv_exe():
    candidates = [shutil.which("uv"), str(Path.home() / ".local/bin/uv"),
                  str(Path(sys.executable).parent / ("uv.exe" if os.name == "nt" else "uv"))]
    return next((p for p in candidates if p and Path(p).is_file()), None)


def available_managers():
    return {"uv": find_uv_exe(), "conda": find_conda_exe()}


def select_manager(available, requested="auto", existing=None):
    if requested not in {"auto", "uv", "conda", "venv"}:
        raise ValueError("Environment manager must be auto, uv, conda or venv.")
    if requested == "auto" and existing:
        if existing.kind != "venv" and not (existing.executable and Path(existing.executable).is_file()):
            raise ValueError(f"Bound {existing.kind} executable is missing. Repair it or explicitly select --env-manager.")
        return existing
    kind = next((k for k in ("uv", "conda") if available.get(k)), "venv") if requested == "auto" else requested
    if kind != "venv" and not available.get(kind):
        raise ValueError(f"{kind} is not installed. Use --install-manager {kind}, or select --env-manager venv.")
    return EnvironmentManager(kind=kind, executable=available.get(kind), runtime_python=existing.runtime_python if existing else None)


def run(command, timeout=900):
    # A failed index request should not consume pip/uv's long default retries.
    # Explicit operator settings (including offline wheelhouses) still win.
    child_env = os.environ.copy()
    for key, value in {"PIP_DEFAULT_TIMEOUT": "15", "PIP_RETRIES": "1",
                       "PIP_DISABLE_PIP_VERSION_CHECK": "1",
                       "UV_HTTP_TIMEOUT": "15", "UV_HTTP_RETRIES": "1"}.items():
        child_env.setdefault(key, value)
    argv = [str(x) for x in command]
    print(f"Environment step: {Path(argv[0]).name} {' '.join(argv[1:3])}", flush=True)
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=child_env)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Environment step timed out after {timeout}s. Inspect the existing environment before retrying; "
                           "for a prepared wheelhouse use UV_OFFLINE=true UV_FIND_LINKS=<directory> "
                           "and PIP_NO_INDEX=1 PIP_FIND_LINKS=<directory>.") from exc
    if result.returncode:
        raise RuntimeError(f"Environment command failed: {(result.stderr or result.stdout)[-1500:]}")
    return result.stdout


def python_in(directory, kind):
    if os.name == "nt":
        return directory / ("python.exe" if kind == "conda" else "Scripts/python.exe")
    return directory / "bin/python"


def validate_name(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in {"base", "platform"}:
        raise ValueError("Use a simple environment name; base and platform are reserved.")


def install_manager(paths, kind):
    """Only called after an interactive choice or explicit --install-manager."""
    if kind == "uv":
        prefix = paths.internal_dir() / "bootstrap"
        python = python_in(prefix, "venv")
        if not python.is_file():
            run([sys.executable, "-m", "venv", str(prefix)])
        run([python, "-m", "pip", "install", "uv"])
        executable = python.parent / ("uv.exe" if os.name == "nt" else "uv")
    elif kind == "conda":
        systems = {"Linux": "Linux", "Darwin": "MacOSX", "Windows": "Windows"}
        arch = {"arm64": "arm64", "aarch64": "aarch64", "x86_64": "x86_64", "AMD64": "x86_64"}.get(platform.machine())
        system = systems.get(platform.system())
        if not arch or not system or (system == "Windows" and arch != "x86_64"):
            raise ValueError("No bundled Miniconda installer for this system; install Conda manually or choose uv/venv.")
        if system == "MacOSX" and arch == "aarch64":
            arch = "arm64"
        suffix = "exe" if os.name == "nt" else "sh"
        installer = paths.cache_dir() / "install" / f"Miniconda3-latest-{system}-{arch}.{suffix}"
        installer.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://repo.anaconda.com/miniconda/{installer.name}", timeout=60) as response, installer.open("wb") as output:
            shutil.copyfileobj(response, output)
        prefix = paths.internal_dir() / "conda"
        command = [installer, "/InstallationType=JustMe", "/RegisterPython=0", "/S", f"/D={prefix}"] if os.name == "nt" else ["bash", installer, "-b", "-p", prefix]
        run(command)
        executable = prefix / ("Scripts/conda.exe" if os.name == "nt" else "bin/conda")
    else:
        raise ValueError("Only uv or conda can be installed.")
    if not executable.is_file():
        raise RuntimeError(f"Manager executable not found after installation: {executable}")
    return str(executable)


def create_interpreter(paths, manager, name, requested_python=None, *, analysis=True):
    directory = paths.root / "env" / name
    python = python_in(directory, manager.kind)
    created = not directory.exists()
    if not created:
        marker = directory / ("conda-meta" if manager.kind == "conda" else "pyvenv.cfg")
        if not python.is_file() or not marker.exists():
            raise RuntimeError(f"Incomplete or incompatible environment at {directory}; inspect or remove it explicitly before retrying.")
        return python, False
    directory.parent.mkdir(parents=True, exist_ok=True)
    if manager.kind == "conda":
        version = requested_python or f"{sys.version_info.major}.{sys.version_info.minor}"
        run([manager.executable, "create", "--prefix", directory, f"python={version}", "pip", *(ANALYSIS_PACKAGES if analysis else []), "--yes"])
    elif manager.kind == "uv":
        run([manager.executable, "venv", "--seed", "--python", requested_python or sys.executable, directory])
    else:
        interpreter = requested_python or sys.executable
        if not Path(interpreter).is_file():
            interpreter = shutil.which(interpreter) or shutil.which(f"python{interpreter}")
        if not interpreter:
            raise ValueError("venv needs an installed Python executable; it cannot download another Python version.")
        run([interpreter, "-m", "venv", directory])
    return python, True


def install_packages(manager, python, packages):
    command = [manager.executable, "pip", "install", "--python", python] if manager.kind == "uv" else [python, "-m", "pip", "install"]
    run([*command, *packages])


def prepare_runtime(paths, manager):
    """Reuse an isolated runtime; bootstrap a private one when invoked from system/base."""
    if manager.runtime_python and Path(manager.runtime_python).is_file():
        return manager.runtime_python
    conda_isolated = (Path(sys.prefix) / "conda-meta").is_dir() and Path(sys.prefix).parent.name == "envs"
    if sys.prefix != sys.base_prefix or conda_isolated:
        manager.runtime_python = sys.executable
    else:
        python, created = create_interpreter(paths, manager, "platform", analysis=False)
        # A source checkout can initialize before a release exists on PyPI.
        source = Path(__file__).resolve().parents[2]
        from rexp.version import __version__
        package = str(source) if (source / "pyproject.toml").is_file() else f"rexprun=={__version__}"
        install_packages(manager, python, [package])
        manager.runtime_python = str(python)
    run([manager.runtime_python, "-c", "import rexp, yaml, pydantic; print('ready')"], timeout=30)
    return manager.runtime_python


def create_environment(paths, name, description, requested_python=None):
    validate_name(name)
    node = load_nodes_config(paths)
    if name in node.environments:
        raise ValueError(f"Environment '{name}' is already registered; inspect and reuse it.")
    if not description or not description.strip():
        raise ValueError("Environment description must not be blank.")
    manager = node.environment_manager
    if manager is None:
        raise ValueError("No environment manager bound. Run rexp init to complete environment setup first.")
    python, created = create_interpreter(paths, manager, name, requested_python)
    if manager.kind != "conda":
        install_packages(manager, python, ANALYSIS_PACKAGES)
    run([python, "-c", "import yaml, pydantic, packaging, numpy; print('ready')"], timeout=30)
    if os.path.normcase(os.path.abspath(python)) == os.path.normcase(os.path.abspath(manager.runtime_python or sys.executable)):
        raise ValueError("Experiment environment must be separate from the platform runtime.")
    node.environments[name] = NodeEnvironment(name=name, python=str(python), manager=manager.kind, description=description.strip())
    save_nodes_config(paths, node)
    return {"name": name, "python": str(python), "created": created, "registered": True, "manager": manager.kind}


def configured_runtime(args):
    # init must remain available to repair a broken binding or select a root.
    if "init" in args or os.environ.get("REXP_RUNTIME_FORWARDED"):
        return None
    from rexp.core.paths import Paths, resolve_platform_root
    try:
        paths = Paths(resolve_platform_root(None))
        node = load_nodes_config(paths)
        target = node.environment_manager.runtime_python if node.environment_manager else None
    except (OSError, ValueError, RuntimeError):
        return None
    if not target or not Path(target).is_file():
        return None
    if os.path.normcase(os.path.abspath(target)) == os.path.normcase(os.path.abspath(sys.executable)):
        return None
    os.environ["REXP_RUNTIME_FORWARDED"] = "1"
    return target


def register_command(runtime_python, bin_directory=None, *, update_path=True):
    """Expose the configured runtime outside its virtual environment.

    Never replace an unrelated command. All POSIX accounts, including root,
    use ~/.local/bin. A Windows .cmd launcher uses the user PATH.
    """
    import shlex
    if bin_directory is None:
        if os.name == 'nt':
            bin_directory = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData/Local')) / 'rexprun/bin'
        else:
            bin_directory = Path.home() / '.local/bin'
    directory = Path(bin_directory)
    directory.mkdir(parents=True, exist_ok=True)
    command = directory / ('rexp.cmd' if os.name == 'nt' else 'rexp')
    marker = 'Managed by rexprun'
    text = (f'@echo off\nrem {marker}\n"{runtime_python}" -m rexp %*\n' if os.name == 'nt' else
            f'#!/bin/sh\n# {marker}\nexec {shlex.quote(str(runtime_python))} -m rexp "$@"\n')
    if command.exists() or command.is_symlink():
        try:
            existing = command.read_text(encoding='utf-8')
        except (OSError, UnicodeError):
            existing = ''
        if marker not in existing:
            if 'rexp.cli.main' not in existing:
                raise ValueError(f'Command {command} already exists and is not managed by rexprun; it was not overwritten.')
        if command.is_symlink():
            # Repair this user's link, never overwrite its possibly system-wide
            # target when replacing an old pip entry or managed launcher.
            command.unlink()
    command.write_text(text, encoding='utf-8')
    if os.name != 'nt':
        command.chmod(0o755)
    in_path = str(directory) in os.environ.get('PATH', '').split(os.pathsep)
    if update_path:
        if os.name == 'nt':
            import winreg
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, 'Environment') as key:
                try:
                    value, _ = winreg.QueryValueEx(key, 'Path')
                except FileNotFoundError:
                    value = ''
                if str(directory).lower() not in value.lower().split(';'):
                    winreg.SetValueEx(key, 'Path', 0, winreg.REG_EXPAND_SZ, value.rstrip(';') + ';' + str(directory))
        else:
            line = f'\n# {marker}\nexport PATH={shlex.quote(str(directory))}:"$PATH"\n'
            if 'zsh' in os.environ.get('SHELL', ''):
                profiles = ['.zprofile', '.zshrc']
            else:
                # Bash reads only the first existing login profile. A .bash_profile
                # must not hide the PATH change made in .profile.
                login = next((name for name in ('.bash_profile', '.bash_login', '.profile')
                              if (Path.home() / name).is_file()), '.profile')
                profiles = [login, '.bashrc']
            for name in profiles:
                profile = Path.home() / name
                current = profile.read_text() if profile.exists() else ''
                if line.strip() not in current:
                    with profile.open('a') as output:
                        output.write(line)
    return {'path': str(command), 'created': True, 'new_terminal_required': not in_path}
