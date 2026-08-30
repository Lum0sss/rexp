"""Skills served to agents must not be empty: bundled package skills must
match the canonical repo skills/, and list_skills must serve them.

After editing skills/<name>/SKILL.md run `python tools/sync_skills.py`.
"""

import tempfile
import unittest
from pathlib import Path

from rexp.core.config import init_platform
from rexp.server.services import list_skills

ROOT = Path(__file__).resolve().parents[1]


class TestBundledSkills(unittest.TestCase):
    def test_bundled_matches_repo(self):
        src = ROOT / "skills"
        bundled = ROOT / "rexp" / "skills"
        repo_dirs = sorted(
            d for d in src.iterdir() if d.is_dir() and (d / "SKILL.md").exists()
        )
        self.assertTrue(repo_dirs, "no skills found under repo skills/")
        for skill_dir in repo_dirs:
            name = skill_dir.name
            bundled_md = bundled / name / "SKILL.md"
            self.assertTrue(
                bundled_md.exists(),
                f"missing bundled {bundled_md}; run `python tools/sync_skills.py`",
            )
            self.assertEqual(
                (skill_dir / "SKILL.md").read_text(encoding="utf-8"),
                bundled_md.read_text(encoding="utf-8"),
                f"stale bundled {bundled_md}; run `python tools/sync_skills.py`",
            )

    def test_list_skills_serves_repo_skills(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = init_platform(Path(tmp) / "root", repo_dir=str(ROOT))
            skills = list_skills(paths)
            self.assertIn("experiment-authoring", skills)
            self.assertIn("platform-operations", skills)


if __name__ == "__main__":
    unittest.main()
