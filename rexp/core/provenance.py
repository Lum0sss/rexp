"""Git commit and environment provenance."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Optional

from rexp.core.storage import write_json, write_text_atomic


NPU_PROBE = r"""
out.update(torch_npu=None, npu_available=False, npu_device_count=0, npu_error=None)
try:
    if out.get("torch_error"):
        raise RuntimeError(out["torch_error"])
    import torch_npu
    import torch
    out["torch_npu"] = getattr(torch_npu, "__version__", "unknown")
    out["npu_available"] = bool(torch.npu.is_available())
    if out["npu_available"]:
        out["npu_device_count"] = torch.npu.device_count()
except ModuleNotFoundError as exc:
    if exc.name != "torch_npu":
        out["npu_error"] = str(exc)
except Exception as exc:
    out["npu_error"] = type(exc).__name__ + ": " + str(exc)
"""


MUSA_PROBE = r"""
out.update(torch_musa=None, musa_available=False, musa_device_count=0, musa_error=None)
try:
    if out.get('torch_error'):
        raise RuntimeError(out['torch_error'])
    import torch_musa
    import torch
    out['torch_musa'] = getattr(torch_musa, '__version__', 'unknown')
    out['musa_available'] = bool(torch.musa.is_available())
    if out['musa_available']:
        out['musa_device_count'] = torch.musa.device_count()
except ModuleNotFoundError as exc:
    if exc.name != 'torch_musa':
        out['musa_error'] = str(exc)
except Exception as exc:
    out['musa_error'] = type(exc).__name__ + ': ' + str(exc)
"""


ENV_PROBE = r"""
import json, platform, sys
out = {"python": sys.version.split()[0], "python_path": sys.executable, "os": platform.platform()}
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda"] = torch.version.cuda
    out["cuda_available"] = bool(torch.cuda.is_available())
except Exception as exc:
    out["torch"] = None
    out["torch_error"] = type(exc).__name__ + ": " + str(exc)
    out["cuda"] = None
    out["cuda_available"] = False
""" + NPU_PROBE + MUSA_PROBE + r"""
try:
    import transformers
    out["transformers"] = transformers.__version__
except Exception:
    out["transformers"] = None
print(json.dumps(out))
"""


PACKAGE_INVENTORY_PROBE = r"""
import importlib.metadata as md, re
installed = {}
seen = set()
# Metadata is traversed in interpreter search order. A package in an inherited
# site-packages directory must not overwrite the environment's own distribution.
for distribution in md.distributions():
    name = distribution.metadata.get('Name')
    if not name:
        continue
    key = re.sub(r'[-_.]+', '-', name).lower()
    if key not in seen:
        installed[name] = distribution.version
        seen.add(key)
"""


def installed_packages(python_executable: str, **process_options) -> dict:
    """Freeze package versions from the run's interpreter for provenance."""
    script = PACKAGE_INVENTORY_PROBE + "\nimport json; print(json.dumps(installed, sort_keys=True))"
    try:
        result = subprocess.run(
            [python_executable, "-c", script], capture_output=True, text=True, timeout=30, **process_options,
        )
        if result.returncode == 0:
            return {"packages": json.loads(result.stdout)}
        return {"packages": {}, "package_inventory_error": result.stderr[-1000:]}
    except Exception as exc:
        return {"packages": {}, "package_inventory_error": f"{type(exc).__name__}: {exc}"}


def get_git_commit(repo: Optional[str | Path]) -> Optional[str]:
    if not repo:
        return None
    try:
        out = subprocess.run(
            ["git", "-c", f"safe.directory={repo}", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def environment_snapshot(python_executable: Optional[str] = None, **process_options) -> dict:
    """Probe a python interpreter (subprocess) or the current one."""
    if python_executable:
        from rexp.core.accelerators import accelerator_runtime_environment
        try:
            out = subprocess.run(
                [str(python_executable), "-c", ENV_PROBE],
                capture_output=True,
                text=True,
                timeout=180,
                **{"env":accelerator_runtime_environment(), **process_options},
            )
            if out.returncode == 0:
                lines = [ln for ln in out.stdout.strip().splitlines() if ln.strip()]
                if lines:
                    return json.loads(lines[-1])
        except Exception:
            pass
        return {"python": "unknown", "python_path": str(python_executable), "os": sys.platform}

    info = {"python": sys.version.split()[0], "python_path": sys.executable, "os": sys.platform}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:
        info["torch"] = None
        info["torch_error"] = type(exc).__name__ + ": " + str(exc)
        info["cuda"] = None
        info["cuda_available"] = False
    exec(NPU_PROBE, {"out": info})
    exec(MUSA_PROBE, {"out": info})
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except Exception:
        info["transformers"] = None
    return info


def write_run_provenance(paths, run: dict, node: Optional[dict] = None, env_info: Optional[dict] = None, *, _delegated=False) -> None:
    if not _delegated:
        from rexp.server import lab_files
        if lab_files.required(paths,run):
            return lab_files.call(paths,run,'provenance',node=node,env_info=env_info)
    meta_dir = paths.run_dir(run["project"], run["version"], run["run_id"]) / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    write_text_atomic(meta_dir / "config.yaml", run.get("config_snapshot") or "")
    prov = {
        "run_id": run["run_id"],
        "project": run["project"],
        "version": run["version"],
        "experiment_name": run.get("experiment_name"),
        "research_topic": run.get("research_topic"), "study": run.get("study"), "stage": run.get("stage"),
        "seed": run.get("seed"),
        "target_node": run.get("target_node"),
        "environment": run.get("environment"),
        "allocated_gpu_ids": (
            json.loads(run["allocated_gpu_ids"]) if run.get("allocated_gpu_ids") is not None else None
        ),
        "platform_git_commit": run.get("git_commit"),
        "submitted_at": run.get("submitted_at"),
        "started_at": run.get("started_at"),
        "finished_at": run.get("finished_at"),
        "status": run.get("status"),
        "prev_run_id": run.get("prev_run_id"),
        "python_executable": run.get("python_executable"),
        "node": node,
    }
    write_json(meta_dir / "provenance.json", prov)
    if env_info:
        write_json(meta_dir / "environment.json", env_info)
