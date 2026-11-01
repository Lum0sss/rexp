"""Provision the lightweight default experiment environment during initialization."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

from rexp.core.conda import conda_info, environment_python, find_conda_exe
from rexp.core.config import load_nodes_config, save_nodes_config
from rexp.core.schemas import NodeEnvironment


def setup_default_environment(paths, name="rexp-default") -> dict:
    node = load_nodes_config(paths)
    if node.environment_manager is not None:
        if "default" in node.environments:
            from rexp.server.scheduler import resolve_env_python
            python = resolve_env_python(node, "default")
            if not python:
                raise RuntimeError("Registered default interpreter is missing; repair it with rexp node env add default --python PATH.")
            return {"created": False, "registered": False, "name": "default",
                    "python": node.environments["default"].python}
        from rexp.server.environments import create_environment
        return create_environment(paths, "default", "轻量 CPU 分析与实验脚本环境；包含 NumPy 和 runner 基础依赖，不含 PyTorch/CUDA；训练、推理前检查并选择兼容环境。")
    if "default" in node.environments:
        return {"created": False, "registered": False, "name": "default"}
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name == "base":
        raise ValueError("Use a dedicated Conda environment name, not base or a directory.")
    info = conda_info()
    directory = next((Path(item) for item in info.get("envs", []) if Path(item).name == name), None)
    created = directory is None
    if created:
        executable = find_conda_exe()
        result = subprocess.run([executable, "create", "--name", name,
                                 f"python={sys.version_info.major}.{sys.version_info.minor}",
                                 "pip", "pyyaml>=6", "pydantic>=2", "packaging>=24", "numpy", "--yes"],
                                capture_output=True, text=True, timeout=900)
        if result.returncode:
            raise RuntimeError(f"Cannot create default Conda environment: {(result.stderr or result.stdout)[-1500:]}")
        info = conda_info()
        directory = next((Path(item) for item in info.get("envs", []) if Path(item).name == name), None)
    if directory is None:
        raise RuntimeError(f"Conda environment '{name}' cannot be located after creation.")
    python = environment_python(directory)
    if not python.is_file() or python.resolve() == Path(sys.executable).resolve():
        raise RuntimeError("Default experiment environment must have its own Python, separate from the platform runtime.")
    check = subprocess.run([str(python), "-c", "import yaml, pydantic, packaging, numpy; print('ready')"],
                           capture_output=True, text=True, timeout=30)
    if check.returncode:
        raise RuntimeError(f"Existing environment '{name}' is missing analysis/runner dependencies; it was not modified. {check.stderr[-800:]}")
    node.environments["default"] = NodeEnvironment(
        name="default", conda_env=name, python=str(python),
        description="轻量 CPU 分析与实验脚本环境；包含 NumPy 和平台 runner 基础依赖，不含 PyTorch/CUDA；训练、推理前检查并选择兼容环境。")
    save_nodes_config(paths, node)
    return {"created": created, "registered": True, "name": name, "python": str(python)}
