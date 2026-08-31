"""Standalone client retries once on transient transport errors."""

import http.client
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))

from rexp_client.api import PlatformClient


class FakeResponse:
    status = 200

    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self):
        return self._payload


class FakeConn:
    def __init__(self, fail_first: bool, error_cls):
        self.calls = 0
        self.fail_first = fail_first
        self.error_cls = error_cls
        self.closed = False

    def request(self, *args, **kwargs):
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise self.error_cls("transient")

    def getresponse(self):
        return FakeResponse(b'{"ok": true, "status": "IDLE"}')

    def close(self):
        self.closed = True


class TestClientRetry(unittest.TestCase):
    def _run(self, error_cls):
        client = PlatformClient("http://test")
        conns = [FakeConn(fail_first=True, error_cls=error_cls), FakeConn(fail_first=False, error_cls=error_cls)]
        with mock.patch.object(PlatformClient, "_new_conn", side_effect=conns):
            out = client.health()
        self.assertEqual(out, {"ok": True, "status": "IDLE"})
        self.assertEqual(conns[0].calls, 1)
        self.assertEqual(conns[1].calls, 1)
        return conns

    def test_retries_once_on_connection_reset(self):
        conns = self._run(ConnectionResetError)
        self.assertTrue(conns[0].closed)  # failed connection is discarded

    def test_retries_once_on_socket_timeout(self):
        import socket

        conns = self._run(socket.timeout)
        self.assertTrue(conns[0].closed)

    def test_reuses_connection_across_requests(self):
        client = PlatformClient("http://test")
        conn = FakeConn(fail_first=False, error_cls=ConnectionResetError)
        with mock.patch.object(PlatformClient, "_new_conn", return_value=conn):
            client.health()
            client.health()
        self.assertEqual(conn.calls, 2)  # same connection, no churn


if __name__ == "__main__":
    unittest.main()
