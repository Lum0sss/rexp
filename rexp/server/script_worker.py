"""Execute one project evaluation or analysis script in a run's Python environment.

This module deliberately uses only the standard library: experiment environments
do not need a second installation of the platform's controller dependencies.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("function", choices=("evaluate", "analyze"))
    parser.add_argument("script")
    parser.add_argument("run_dir")
    parser.add_argument("result_file")
    args = parser.parse_args()
    script = Path(args.script)
    sys.path.insert(0, str(script.parent.parent))
    spec = importlib.util.spec_from_file_location("rexp_project_script", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load project script: {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = getattr(module, args.function)(Path(args.run_dir))
    Path(args.result_file).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
