"""Repository hygiene tests: prevent private IPs from leaking into tracked source."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import unittest

from tests.helpers import REPO

PRIVATE_IP_RE = re.compile(r"(?<![0-9.])(?:10\.100\.|192\.168\.)")
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
SKIP_DIRS = {"__pycache__", "node_modules", "dist", ".git"}
SKIP_SUFFIXES = {
    ".pyc", ".pyo", ".png", ".jpg", ".jpeg", ".gif", ".ico",
    ".woff", ".woff2", ".ttf", ".eot", ".webp", ".pdf",
}
SCAN_DIRS = ("rexp", "web/src", "monitor/server")


class TestRepoHygiene(unittest.TestCase):
    def test_no_hardcoded_private_ips_in_source_trees(self):
        hits: list[str] = []
        for rel_dir in SCAN_DIRS:
            base = REPO / rel_dir
            self.assertTrue(base.is_dir(), f"Expected source directory missing: {rel_dir}")
            for path in sorted(base.rglob("*")):
                if not path.is_file():
                    continue
                if any(part in SKIP_DIRS for part in path.parts):
                    continue
                if path.suffix.lower() in SKIP_SUFFIXES:
                    continue
                try:
                    text = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                rel = path.relative_to(REPO).as_posix()
                for lineno, line in enumerate(text.splitlines(), start=1):
                    if PRIVATE_IP_RE.search(line):
                        hits.append(f"{rel}:{lineno}: {line.strip()}")
        self.assertEqual(
            hits,
            [],
            "Hardcoded private IPs (10.100.* / 192.168.*) found in source:\n" + "\n".join(hits),
        )

    def test_hub_login_help_uses_sanitized_placeholder_url(self):
        env = {**os.environ, "COLUMNS": "200", "NO_COLOR": "1", "TERM": "dumb"}
        res = subprocess.run(
            [sys.executable, "-m", "rexp", "hub", "login", "--help"],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        output = ANSI_ESCAPE_RE.sub("", res.stdout + res.stderr)
        self.assertIn("http://<HUB_IP>:8800", output)
        self.assertNotIn("10.100.", output)


if __name__ == "__main__":
    unittest.main()
