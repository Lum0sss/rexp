"""Agent kit export (`lab agent-kit export`)."""

from __future__ import annotations

import json

from tests.helpers import PlatformTestCase


class TestAgentKit(PlatformTestCase):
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

