"""Standalone client retries once on transient transport errors."""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))

from rexp_client.api import PlatformClient


class TestClientRetry(unittest.TestCase):
    def _fake_response(self, payload: bytes):
        resp = mock.Mock()
        resp.read.return_value = payload
        resp.__enter__ = mock.Mock(return_value=resp)
        resp.__exit__ = mock.Mock(return_value=False)
        return resp

    def test_retries_once_on_connection_reset(self):
        client = PlatformClient("http://test")
        calls = {"n": 0}

        def fake(url, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionResetError(10054, "remote closed")
            return self._fake_response(b'{"ok": true, "status": "IDLE"}')

        with mock.patch("urllib.request.urlopen", side_effect=fake):
            out = client.health()
        self.assertEqual(out, {"ok": True, "status": "IDLE"})
        self.assertEqual(calls["n"], 2)

    def test_retries_once_on_socket_timeout(self):
        import socket

        client = PlatformClient("http://test")
        calls = {"n": 0}

        def fake(url, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise socket.timeout("timed out")
            return self._fake_response(b"{}")

        with mock.patch("urllib.request.urlopen", side_effect=fake):
            out = client.health()
        self.assertEqual(out, {})
        self.assertEqual(calls["n"], 2)


if __name__ == "__main__":
    unittest.main()
