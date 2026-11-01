"""Use a fresh experiment interpreter, matching the runner's real loader."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tests.helpers import PlatformTestCase, REPO


class TestExperimentLoading(unittest.TestCase):
    def load(self, root, code):
        return subprocess.run(
            [sys.executable, "-c", code, str(root)], cwd=root,
            env={**os.environ, "PYTHONPATH": str(REPO)},
            capture_output=True, text=True, timeout=30,
        )

    def test_sibling_import_lazy_import_file_location_and_dataclass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp = root / "research" / "p" / "v1" / "experiment"
            exp.mkdir(parents=True)
            (exp / "controller.py").write_text("class Experiment: pass\n")
            (exp / "lazy_helper.py").write_text("VALUE = 17\n")
            (exp / "input.txt").write_text("project input")
            (exp / "experiment.py").write_text('''
from dataclasses import dataclass
from pathlib import Path
from controller import Experiment
@dataclass
class Record:
    value: int
def later():
    from lazy_helper import VALUE
    return VALUE, Path(__file__).with_name("input.txt").read_text(), Record(2).value
''')
            result = self.load(root, '''
import json, sys
from pathlib import Path
from rexp.core.paths import Paths
from rexp.server.runner import _load_experiment
before = Path.cwd()
module = _load_experiment(Paths(sys.argv[1]), {"project":"p", "version":"v1", "run_id":"run_001"})
assert Path.cwd() == before
print(json.dumps(module.later()))
''')
            self.assertEqual(result.returncode, 0, result.stderr)

            self.assertEqual(json.loads(result.stdout), [17, "project input", 2])

    def test_default_template_imports_real_helper_and_reports_child_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp = root / "research" / "p" / "v1" / "experiment"
            exp.mkdir(parents=True)
            template = REPO / "rexp/cli/templates/default/experiment"
            for source in template.glob("*.py"):
                (exp / source.name).write_bytes(source.read_bytes())
            result = self.load(root, '''
import sys
from pathlib import Path
from rexp.core.paths import Paths
from rexp.server.runner import _load_experiment
module = _load_experiment(Paths(sys.argv[1]), {"project":"p", "version":"v1", "run_id":"run_001"})
assert module.sample_record(3, "test") == {"sample":3, "experiment":"test"}
from experiment_helpers import run_logged_subprocess
log = Path(sys.argv[1]) / "runs/p/v1/run_001/logs/science.log"
try:
    run_logged_subprocess([sys.executable, "-c", "raise ValueError('Frozen calibration is required')"], log)
except RuntimeError as exc:
    assert "ValueError: Frozen calibration is required" in str(exc), str(exc)
    assert str(log) in str(exc)
    assert "Traceback" in log.read_text()
else:
    raise AssertionError("child failure should be reported")
run_logged_subprocess([sys.executable, "-c", "print('ok')"], log)
assert log.read_text().strip() == "ok"
''')
            self.assertEqual(result.returncode, 0, result.stderr)


class TestEntryFailureLog(PlatformTestCase):
    def test_entry_failure_preserves_traceback_in_experiment_log(self):
        self.create_project()
        entry = self.root / "research/p1/v1/experiment/experiment.py"
        entry.write_text("raise ValueError('invalid calibration configuration')\n")
        run_id = self.submit()
        result = subprocess.run(
            [sys.executable, "-m", "rexp.server.runner", "--root", str(self.root), "--run-id", run_id],
            cwd=REPO, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        store = self.store()
        try:
            run = store.get_run(run_id)
        finally:
            store.close()
        self.assertEqual(run["status"], "FAILED")
        self.assertEqual(run["error_message"], "ValueError: invalid calibration configuration")
        log = (self.root / f"runs/p1/v1/{run_id}/logs/experiment.log").read_text()
        self.assertIn("Traceback", log)
        self.assertIn("invalid calibration configuration", log)
