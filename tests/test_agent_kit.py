"""Agent kit export (`lab agent-kit export`)."""

from __future__ import annotations

import json
from unittest import mock

from rexp.core.paths import Paths
from rexp.core import resources
from tests.helpers import PlatformTestCase


class TestAgentKit(PlatformTestCase):
    def test_installed_package_resources_are_available(self):
        paths = Paths(self.root)
        with mock.patch.object(resources, "_source_roots", return_value=iter(())):
            self.assertTrue((resources.template_root(paths) / "default" / "configs" / "smoke.yaml").is_file())
            for name in ("schemas.md", "使用说明书.md"):
                self.assertTrue(resources.documentation_file(paths, name).is_file())
        self.assertTrue((resources.PACKAGE_ROOT / "skills" / "platform-operations" / "SKILL.md").is_file())

    def test_export_kit(self):
        out = self.root / "kit"
        self.run_cli("agent-kit", "export", "--out", str(out))
        expected = [
            "README.md",
            "skills/experiment-authoring/SKILL.md",
            "skills/platform-operations/SKILL.md",
            "facts/platform_facts.json",
            "facts/schemas.md",
            "templates/default/configs/smoke.yaml",
            "templates/default/experiment/experiment.py",
            "templates/dlm_kv_staleness/configs/smoke.yaml",
            "docs/使用说明书.md",
        ]
        for rel in expected:
            self.assertTrue((out / rel).exists(), rel)
        facts = json.loads((out / "facts" / "platform_facts.json").read_text(encoding="utf-8"))
        self.assertIn("node", facts)
        self.assertIn("gpu_count", facts["node"])
        self.assertIn("environments", facts)
        self.assertIn("schedule", facts)
        readme = (out / "README.md").read_text(encoding="utf-8")
        self.assertIn("Agent 工作流", readme)
