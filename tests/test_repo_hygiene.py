"""Repository hygiene tests: prevent private IPs from leaking into tracked source."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import unittest

from tests.helpers import REPO

PRIVATE_IP_RE = re.compile(
    r"(?<![0-9.])(?:"
    r"10(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}|"
    r"172\.(?:1[6-9]|2\d|3[01])(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}|"
    r"192\.168(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}"
    r")(?![0-9.])"
)
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
SKIP_DIRS = {"__pycache__", "node_modules", "dist", ".git"}
SKIP_SUFFIXES = {
    ".pyc", ".pyo", ".png", ".jpg", ".jpeg", ".gif", ".ico",
    ".woff", ".woff2", ".ttf", ".eot", ".webp", ".pdf",
}
SCAN_DIRS = ("rexp", "web/src", "tools")


def _clean_cli_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("FORCE_COLOR", None)
    env.pop("CLICOLOR_FORCE", None)
    env.update({
        "COLUMNS": "200",
        "NO_COLOR": "1",
        "TERM": "dumb",
        "PYTHONUTF8": "1",
    })
    return env


class TestRepoHygiene(unittest.TestCase):
    def test_no_hardcoded_private_ips_in_source_trees(self):
        hits: list[str] = []
        scanned_files = 0
        for rel_dir in SCAN_DIRS:
            base = REPO / rel_dir
            self.assertTrue(base.is_dir(), f"Expected source directory missing: {rel_dir}")
            for path in sorted(base.rglob("*")):
                if not path.is_file():
                    continue
                rel_path = path.relative_to(REPO)
                if any(part in SKIP_DIRS for part in rel_path.parts):
                    continue
                if path.suffix.lower() in SKIP_SUFFIXES:
                    continue
                try:
                    text = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                scanned_files += 1
                rel = rel_path.as_posix()
                for lineno, line in enumerate(text.splitlines(), start=1):
                    if PRIVATE_IP_RE.search(line):
                        hits.append(f"{rel}:{lineno}: {line.strip()}")
        self.assertGreater(scanned_files, 0, "Expected at least one source file to be scanned")
        self.assertEqual(
            hits,
            [],
            "Hardcoded RFC1918 private IPs found in source:\n" + "\n".join(hits),
        )

    def test_hub_help_uses_sanitized_placeholder_urls(self):
        env = _clean_cli_env()
        for subcmd, expected_placeholder in (
            ("login", "http://<HUB_IP>:8800"),
            ("node-add", "http://<NODE_IP>:8787"),
        ):
            with self.subTest(subcmd=subcmd):
                res = subprocess.run(
                    [sys.executable, "-m", "rexp", "hub", subcmd, "--help"],
                    cwd=REPO,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=60,
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                output = ANSI_ESCAPE_RE.sub("", res.stdout + res.stderr)
                self.assertIn(expected_placeholder, output)
                self.assertIsNone(PRIVATE_IP_RE.search(output), f"Private IP leaked in help:\n{output}")

    def test_private_local_notes_are_not_tracked_by_git(self):
        if not (REPO / ".git").exists():
            self.skipTest("Not running inside a Git checkout")
        res = subprocess.run(
            ["git", "ls-files", "--", "journal.md", "WORKLIST.md", ".local-notes"],
            cwd=REPO,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        tracked = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        self.assertEqual(
            tracked,
            [],
            f"Private local notes must NEVER be tracked by Git: {tracked}",
        )


if __name__ == "__main__":
    unittest.main()
