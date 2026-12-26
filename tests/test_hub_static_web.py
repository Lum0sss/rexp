"""Tests for static SPA asset hosting in rexp.hub.http_api."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
from urllib.error import HTTPError
from urllib.request import urlopen

from rexp.hub.http_api import make_hub_server


class TestHubStaticWeb(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.web_dist = self.root / "web-dist"
        (self.web_dist / "assets").mkdir(parents=True)
        (self.web_dist / "index.html").write_text(
            "<!doctype html><title>REXP Lab Hub</title><script src='/assets/app.js'></script>",
            encoding="utf-8",
        )
        (self.web_dist / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")
        (self.root / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")

        self.server = make_hub_server(str(self.root / "hub"), "127.0.0.1", 0, admin_ttl_seconds=60.0)
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.server._hub_store.close()
        self.thread.join(timeout=3)
        self.tmp.cleanup()

    def test_serves_spa_index_and_hashed_assets(self):
        with mock.patch.dict(os.environ, {"REXP_WEB_DIST": str(self.web_dist)}):
            with urlopen(f"http://127.0.0.1:{self.port}/", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/html", resp.headers.get("Content-Type", ""))
                self.assertEqual(resp.headers.get("Cache-Control"), "no-store")
                self.assertIn("REXP Lab Hub", resp.read().decode("utf-8"))

            with urlopen(f"http://127.0.0.1:{self.port}/assets/app.js", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/javascript", resp.headers.get("Content-Type", ""))
                self.assertIn("immutable", resp.headers.get("Cache-Control", ""))
                self.assertEqual(resp.read().decode("utf-8"), "console.log('ok');")

    def test_blocks_path_traversal_and_preserves_api_routes(self):
        with mock.patch.dict(os.environ, {"REXP_WEB_DIST": str(self.web_dist)}):
            with self.assertRaises(HTTPError) as err:
                urlopen(f"http://127.0.0.1:{self.port}/../secret.txt", timeout=5)
            self.assertIn(err.exception.code, (401, 404))

            with urlopen(f"http://127.0.0.1:{self.port}/api/v1/hub/health", timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")

    def test_blocks_null_byte_backslash_and_windows_drive_paths(self):
        import http.client

        with mock.patch.dict(os.environ, {"REXP_WEB_DIST": str(self.web_dist)}):
            for bad_path in (
                "/%00index.html",
                "/assets/app%00.js",
                "/assets%5capp.js",
                "/C:/Windows/win.ini",
                "/%2fserver/share/file.txt",
            ):
                with self.subTest(bad_path=bad_path):
                    conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
                    try:
                        conn.request("GET", bad_path)
                        resp = conn.getresponse()
                        resp.read()
                        self.assertEqual(resp.status, 400)
                    finally:
                        conn.close()


if __name__ == "__main__":
    unittest.main()
