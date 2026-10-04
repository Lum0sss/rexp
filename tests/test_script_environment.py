"""Evaluation and analysis must use the Python frozen on the run."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tests.helpers import PlatformTestCase


class TestScriptEnvironment(PlatformTestCase):
    def test_cli_eval_and_analysis_use_recorded_experiment_python(self):
        environment = self.root.parent / "research-venv"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(environment)], check=True)
        python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        site_packages = Path(subprocess.check_output(
            [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True,
        ).strip())
        (site_packages / "only_in_research_env.py").write_text("VALUE = 73\n", encoding="utf-8")

        self.create_project()
        run_id = self.submit()
        store = self.store()
        store.update_run(run_id, status="COMPLETED", python_executable=str(python))
        store.close()
        project = self.root / "research" / "p1" / "v1"
        (project / "evaluation" / "only_env.py").write_text(
            "import sys\nimport only_in_research_env\n"
            "def evaluate(run_dir):\n"
            "    return {'python': sys.executable, 'value': only_in_research_env.VALUE}\n",
            encoding="utf-8",
        )
        (project / "analysis" / "only_env.py").write_text(
            "import sys\nimport only_in_research_env\n"
            "def analyze(run_dir):\n"
            "    (run_dir / 'analysis' / 'interpreter.txt').write_text(sys.executable)\n"
            "    return {'value': only_in_research_env.VALUE}\n",
            encoding="utf-8",
        )

        self.run_cli("run", "eval", run_id, "--evaluator", "only_env")
        self.run_cli("run", "analyze", run_id, "--script", "only_env")
        run_dir = self.root / "runs" / "p1" / "v1" / run_id
        metrics = json.loads((run_dir / "evaluation" / "metrics.json").read_text())
        self.assertEqual(metrics["only_env"], {"python": str(python), "value": 73})
        self.assertEqual((run_dir / "analysis" / "interpreter.txt").read_text(), str(python))
        self.assertTrue((run_dir / "logs" / "evaluation-only_env.log").exists())

        (project / "evaluation" / "missing_dep.py").write_text(
            "import package_missing_from_research_env_xyz\n"
            "def evaluate(run_dir):\n    return {}\n",
            encoding="utf-8",
        )
        failed = self.run_cli("run", "eval", run_id, "--evaluator", "missing_dep", check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn(str(python), failed.stdout + failed.stderr)
        self.assertIn("ModuleNotFoundError", failed.stdout + failed.stderr)
