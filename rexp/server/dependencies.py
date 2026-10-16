"""Check and explicitly install a project's declared experiment dependencies."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from rexp.core.config import load_nodes_config
from rexp.core.paths import Paths
from rexp.core.provenance import PACKAGE_INVENTORY_PROBE
from rexp.core.state_store import StateStore
from rexp.core.storage import write_json
from rexp.server.scheduler import resolve_env_python


_PROBE = PACKAGE_INVENTORY_PROBE + """
import importlib.metadata as md, json, os, platform, sys
markers = {
    'python_version': '.'.join(map(str, sys.version_info[:2])),
    'python_full_version': platform.python_version(),
    'os_name': os.name,
    'sys_platform': sys.platform,
    'platform_machine': platform.machine(),
    'platform_system': platform.system(),
    'platform_release': platform.release(),
    'platform_version': platform.version(),
    'platform_python_implementation': platform.python_implementation(),
    'implementation_name': sys.implementation.name,
    'implementation_version': platform.python_version(),
}
print(json.dumps({'installed': installed, 'markers': markers, 'python': sys.executable, 'prefix': sys.prefix}))
"""
_ACTIVE = {"RUNNING", "PAUSING"}


def _requirements(paths: Paths, project: str, version: str) -> tuple[Path, str, list[Requirement]]:
    file = paths.project_dir(project, version) / "requirements.txt"
    if not file.is_file():
        raise FileNotFoundError(f"project requirements not found: {file}")
    content = file.read_text(encoding="utf-8")
    parsed = []
    for number, raw in enumerate(content.splitlines(), 1):
        line = re.split(r"\s+#", raw, maxsplit=1)[0].strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-"):
            raise ValueError(f"{file}:{number}: pip options/includes are not supported")
        try:
            requirement = Requirement(line)
        except Exception as exc:
            raise ValueError(f"{file}:{number}: invalid requirement {line!r}: {exc}") from exc
        if requirement.url:
            raise ValueError(f"{file}:{number}: direct URLs are not supported; use a version constraint")
        if requirement.extras:
            raise ValueError(f"{file}:{number}: package extras are not supported; list their dependencies explicitly")
        parsed.append(requirement)
    if not parsed:
        raise ValueError(f"no package requirements in {file}")
    return file, hashlib.sha256(content.encode("utf-8")).hexdigest(), parsed


def check_project_dependencies(paths: Paths, project: str, version: str, environment: str) -> dict:
    file, digest, requirements = _requirements(paths, project, version)
    node = load_nodes_config(paths)
    if environment not in node.environments:
        raise ValueError(f"experiment environment '{environment}' is not registered")
    python = resolve_env_python(node, environment)
    if not python:
        raise FileNotFoundError(f"Python for experiment environment '{environment}' cannot be resolved")
    probe = subprocess.run([python, "-c", _PROBE], capture_output=True, text=True, timeout=60)
    if probe.returncode:
        raise RuntimeError(f"cannot inspect {python}: {probe.stderr[-1000:]}")
    facts = json.loads(probe.stdout)
    installed = {canonicalize_name(k): v for k, v in facts["installed"].items()}
    items = []
    for requirement in requirements:
        current = installed.get(canonicalize_name(requirement.name))
        if requirement.marker and not requirement.marker.evaluate(environment=facts["markers"]):
            status = "skipped"
        elif current is None:
            status = "missing"
        elif current not in requirement.specifier:
            status = "version_conflict"
        else:
            status = "satisfied"
        items.append({"requirement": str(requirement), "installed": current, "status": status})
    return {
        "project": project, "version": version, "requirements_file": str(file), "sha256": digest,
        "requirements": items, "ready": all(i["status"] in ("satisfied", "skipped") for i in items),
        **environment_mutation_info(paths, environment, python=python, facts=facts),
    }


def environment_mutation_info(paths: Paths, environment: str, *, python=None, facts=None) -> dict:
    from rexp.server.services import scheduler_info

    node = load_nodes_config(paths)
    if environment not in node.environments:
        raise ValueError(f"experiment environment '{environment}' is not registered")
    python = python or resolve_env_python(node, environment)
    if not python:
        raise FileNotFoundError(f"Python for experiment environment '{environment}' cannot be resolved")
    if facts is None:
        probe = subprocess.run([python, "-c", _PROBE], capture_output=True, text=True, timeout=60)
        if probe.returncode:
            raise RuntimeError(f"cannot inspect {python}: {probe.stderr[-1000:]}")
        facts = json.loads(probe.stdout)
    from rexp.core.process import is_process_group_alive

    aliases = {environment}
    for name in node.environments:
        resolved = resolve_env_python(node, name)
        if resolved and Path(resolved).expanduser().absolute() == Path(python).expanduser().absolute():
            aliases.add(name)
    store = StateStore(paths)
    try:
        users = [r for r in store.list_runs() if (r.get("environment") or "default") in aliases]
    finally:
        store.close()
    return {
        "environment": environment, "python": python, "environment_prefix": facts["prefix"],
        "active_runs": [r["run_id"] for r in users if r["status"] in _ACTIVE or is_process_group_alive(r.get("pid"))],
        "scheduler_status": scheduler_info(paths)["status"], "existing_run_count": len(users),
        "is_platform_python": Path(facts["prefix"]).resolve() == Path(sys.prefix).resolve(),
    }


def ensure_environment_modifiable(info: dict) -> None:
    if info["active_runs"]:
        raise RuntimeError(f"environment '{info['environment']}' has active runs: {info['active_runs']}")
    if info["scheduler_status"] not in ("OFF", "ERROR"):
        raise RuntimeError("stop the scheduler before changing an experiment environment")
    if info["is_platform_python"]:
        raise RuntimeError("experiment dependencies cannot be installed into the platform Python")


def install_environment_dependencies(paths: Paths, environment: str, *, research=False) -> dict:
    info = environment_mutation_info(paths, environment)
    ensure_environment_modifiable(info)
    packages = ["pyyaml", "pydantic", "typer", "rich"]
    if research:
        packages += ["numpy", "transformers", "accelerate", "datasets", "huggingface_hub", "safetensors", "einops", "tqdm"]
    completed = subprocess.run([info["python"], "-m", "pip", "install", *packages], capture_output=True, text=True)
    # Failed installations can change some packages too: invalidate either way.
    store = StateStore(paths)
    try:
        store.delete_env_cache(environment)
    finally:
        store.close()
    if completed.returncode:
        raise RuntimeError(f"pip failed (exit {completed.returncode}): {(completed.stdout + completed.stderr)[-2000:]}")
    return {"environment": environment, "python": info["python"], "packages": packages, "installed": True}


def install_project_dependencies(
    paths: Paths, project: str, version: str, environment: str, expected_sha256: str,
) -> dict:
    before = check_project_dependencies(paths, project, version, environment)
    if before["sha256"] != expected_sha256:
        raise ValueError("requirements.txt changed since the check; run deps check again")
    ensure_environment_modifiable(before)
    python = before["python"]
    completed = subprocess.run(
        [python, "-m", "pip", "install", "-r", before["requirements_file"]],
        capture_output=True, text=True,
    )
    try:
        after = check_project_dependencies(paths, project, version, environment)
    except Exception as exc:
        after = {"error": f"{type(exc).__name__}: {exc}"}
    record = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "before": before, "after": after, "pip_exit_code": completed.returncode,
    }
    audit = paths.internal_dir() / "dependency-installs"
    audit.mkdir(parents=True, exist_ok=True)
    record_file = audit / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{uuid4().hex}.json"
    write_json(record_file, record)
    record["record_file"] = str(record_file)
    if completed.returncode:
        raise RuntimeError(
            f"pip failed in {python} (exit {completed.returncode}); record: {record_file}\n"
            f"{(completed.stdout + completed.stderr)[-2000:]}"
        )
    if not after.get("ready"):
        raise RuntimeError(f"dependencies remain missing or conflicting in {python}; record: {record_file}")
    return record
