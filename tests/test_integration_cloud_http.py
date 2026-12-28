"""100% Real HTTP Integration Tests for Cloud Providers (AutoDL, SCNet, MornAI) over real TCP sockets."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import unittest
from urllib.parse import parse_qs, urlsplit

from rexp.hub.plugins.providers.autodl import AutoDLProvider
from rexp.hub.plugins.providers.mornai import MornAIProvider
from rexp.hub.plugins.providers.scnet import SCNetProvider, sign_scnet_request


def _make_jwt(expire_ms: int) -> str:
    hdr = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode("ascii").rstrip("=")
    body = base64.urlsafe_b64encode(json.dumps({"expireTime": expire_ms}).encode("utf-8")).decode("ascii").rstrip("=")
    return f"{hdr}.{body}.sig"


class _RealCloudStubServer:
    """Real local ThreadingHTTPServer bound to 127.0.0.1:0 implementing upstream cloud HTTP APIs."""

    def __init__(self, handler_fn) -> None:
        self._handler_fn = handler_fn

        class _H(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _handle(self) -> None:
                cl = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(cl) if cl > 0 else b""
                body = json.loads(raw.decode("utf-8")) if raw else None
                parsed = urlsplit(self.path)
                query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
                status, payload = handler_fn(self.command, parsed.path, query, dict(self.headers.items()), body)
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = _handle
            do_POST = _handle

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)


class TestRealCloudProvidersHttp(unittest.TestCase):
    def test_autodl_standard_pro_isolation_host_port_split_and_pro_power(self) -> None:
        state = {"fail_standard": False, "pro_power_calls": []}

        def _handler(method: str, path: str, query: dict, headers: dict, body: dict | None):
            if path == "/api/v1/instance":
                if state["fail_standard"]:
                    return 200, {"code": "AuthExpired", "msg": "web token expired"}
                page = int((body or {}).get("page_index", 1))
                if page == 1:
                    return 200, {
                        "code": "Success",
                        "data": {
                            "max_page": 2,
                            "list": [
                                {
                                    "uuid": "std-1",
                                    "machine_alias": "4090-std",
                                    "region_name": "westDC",
                                    "status": "running",
                                    "gpu_name": "RTX 4090",
                                    "req_gpu_amount": 1,
                                    "payg_price": 2380,
                                    "start_mode": "gpu",
                                    "proxy_host": "connect.autodl.example:28123",
                                },
                                {
                                    "uuid": "std-nogpu",
                                    "machine_alias": "278-nogpu",
                                    "region_name": "bj-B1",
                                    "status": "running",
                                    "snapshot_gpu_alias_name": "RTX 4090",
                                    "req_gpu_amount": 4,
                                    "payg_price": 8700,
                                    "start_mode": "non_gpu",
                                    "proxy_host": "connect.autodl.example:41039",
                                },
                            ],
                        },
                    }
                return 200, {"code": "Success", "data": {"max_page": 2, "list": []}}

            if path == "/api/v1/dev/instance/pro/list":
                return 200, {
                    "code": "Success",
                    "data": {
                        "max_page": 1,
                        "list": [
                            {
                                "instance_uuid": "pro-1",
                                "name": "pro-h100",
                                "data_center": "dc-pro",
                                "status": "running",
                                "gpu_name": "H100",
                                "gpu_count": 2,
                                "ssh_command": "ssh -p 22000 root@pro.example",
                            }
                        ],
                    },
                }

            if path == "/api/v1/dev/instance/pro/power_off":
                state["pro_power_calls"].append((headers.get("Authorization"), body))
                return 200, {"code": "Success", "data": {"stopped": True}}

            if path == "/api/v1/wallet":
                return 200, {"code": "Success", "data": {"assets": 123450}}

            if path == "/api/v1/bill/list":
                return 200, {"code": "Success", "data": {"list": [{"id": "b1", "amount": 4500}]}}

            return 404, {"code": "NotFound"}

        srv = _RealCloudStubServer(_handler)
        try:
            prov = AutoDLProvider(
                web_token="web-tok",
                dev_token="dev-tok",
                www_base=srv.base_url,
                dev_base=srv.base_url,
            )
            status = prov.provider_status()
            self.assertTrue(status["capabilities"]["hasWebToken"])
            self.assertTrue(status["capabilities"]["hasDevToken"])

            res = prov.list_instances(page_size=2)
            self.assertEqual({i["id"] for i in res["instances"]}, {"std-1", "std-nogpu", "pro-1"})
            std_inst = next(i for i in res["instances"] if i["id"] == "std-1")
            # proxy_host:port split cleanly!
            self.assertEqual(std_inst["ssh"]["host"], "connect.autodl.example")
            self.assertEqual(std_inst["ssh"]["port"], 28123)
            self.assertEqual(std_inst["hourlyPrice"], 2.38)
            self.assertEqual(std_inst["gpuHourlyPrice"], 2.38)
            self.assertFalse(std_inst["nonGpuMode"])

            # AutoDL non_gpu mode uses nonGpuPrice (0.1 CNY/h), NOT full 4-GPU payg_price (8.7),
            # and reads snapshot_gpu_alias_name when gpu_name is absent!
            ng_inst = next(i for i in res["instances"] if i["id"] == "std-nogpu")
            self.assertEqual(ng_inst["gpuName"], "RTX 4090")
            self.assertEqual(ng_inst["gpuCount"], 4)
            self.assertEqual(ng_inst["startMode"], "non_gpu")
            self.assertTrue(ng_inst["nonGpuMode"])
            self.assertEqual(ng_inst["hourlyPrice"], 0.1)
            self.assertEqual(ng_inst["gpuHourlyPrice"], 8.7)

            # Standard expiry does NOT block Pro instances!
            state["fail_standard"] = True
            res_partial = prov.list_instances()
            self.assertEqual([i["id"] for i in res_partial["instances"]], ["pro-1"])
            self.assertIn("standard", res_partial["regionErrors"])

            # Pro instance power action routes to /pro/power_off using dev_token!
            pwr = prov.power_action("pro-1", "off")
            self.assertTrue(pwr["ok"])
            self.assertEqual(pwr["tier"], "pro")
            self.assertEqual(len(state["pro_power_calls"]), 1)
            self.assertEqual(state["pro_power_calls"][0][0], "dev-tok")

            # Wallet & bills normalization
            self.assertEqual(prov.get_wallet()["balance"], 123.45)
            bills = prov.list_bills()
            self.assertEqual(bills["bills"][0]["amountCny"], 4.5)
        finally:
            srv.close()

    def test_scnet_real_hmac_empty_token_non_cache_disabled_center_and_ssh(self) -> None:
        state = {"token_calls": 0, "stop_bodies": []}
        valid_jwt = _make_jwt(int(time.time() * 1000) + 3_600_000)

        def _handler(method: str, path: str, query: dict, headers: dict, body: dict | None):
            low_h = {k.lower(): v for k, v in headers.items()}
            if path == "/api/user/v3/tokens":
                state["token_calls"] += 1
                expected = sign_scnet_request("AK-TEST", "SK-TEST", "u-alice", low_h["timestamp"])
                if low_h.get("signature") != expected:
                    return 401, {"code": "401", "msg": "bad signature"}
                if state["token_calls"] == 1:
                    # Return empty tokens first — MUST NOT be cached infinitely!
                    return 200, {"code": "0", "data": [{"clusterId": "101", "clusterName": "c1", "token": ""}]}
                return 200, {"code": "0", "data": [{"clusterId": "101", "clusterName": "c1", "token": valid_jwt}]}

            if path == "/ac/openapi/v2/center":
                return 200, {
                    "code": "0",
                    "data": {
                        "name": "center-101",
                        "aiUrls": [
                            {"enable": False, "url": "http://127.0.0.1:1/disabled"},
                            {"enable": True, "url": srv.base_url},
                        ],
                    },
                }

            if path == "/ai/openapi/v2/notebook/list":
                return 200, {
                    "code": "0",
                    "data": {
                        "total": 1,
                        "records": [
                            {
                                "id": "nb-42",
                                "notebookName": "dcu-eval",
                                "notebookStatus": "Running",
                                "acceleratorMode": "BW-1",
                                "acceleratorNumber": 4,
                            }
                        ],
                    },
                }

            if path == "/ai/openapi/v2/notebook/detail":
                return 200, {
                    "code": "0",
                    "data": {
                        "sshUrl": "ssh -p 30222 root@nb.scnet.example",
                        "serviceIp": "nb.scnet.example:30222",
                        "node": "cn-01",
                        "sshPassword": "pw",
                    },
                }

            if path == "/ai/openapi/v2/notebook/actions/stop":
                state["stop_bodies"].append(body)
                return 200, {"code": "0", "data": {"ok": True}}

            return 404, {"code": "404", "msg": "not found"}

        srv = _RealCloudStubServer(_handler)
        try:
            prov = SCNetProvider(
                user="u-alice",
                access_key="AK-TEST",
                secret_key="SK-TEST",
                api_base=srv.base_url,
                www_base=srv.base_url,
            )
            # First call gets empty tokens -> 0 instances, NOT cached
            r1 = prov.list_instances()
            self.assertEqual(r1["instances"], [])
            # Second call refetches tokens -> gets valid JWT & skips disabled center URL!
            r2 = prov.list_instances()
            self.assertEqual(state["token_calls"], 2)
            self.assertEqual([i["id"] for i in r2["instances"]], ["nb-42"])

            ssh_res = prov.get_ssh_info("nb-42", cluster_id="101")
            self.assertEqual(ssh_res["ssh"]["host"], "nb.scnet.example")
            self.assertEqual(ssh_res["ssh"]["port"], 30222)
            self.assertEqual(ssh_res["ssh"]["user"], "root")
            self.assertIn("ssh -p 30222", ssh_res["ssh"]["commandHint"])

            prov.power_action("nb-42", "off", cluster_id="101", save_env=True)
            self.assertEqual(state["stop_bodies"][0]["saveEnv"], True)
        finally:
            srv.close()

    def test_mornai_ok_false_ssrf_guard_billing_false_and_safe_ports(self) -> None:
        # file:// SSRF MUST be rejected immediately
        with self.assertRaises(ValueError):
            MornAIProvider(token="tok", base_url="file:///etc/passwd")

        def _handler(method: str, path: str, query: dict, headers: dict, body: dict | None):
            if path == "/api/v1/instances":
                return 200, {
                    "ok": True,
                    "data": [
                        {"id": "", "name": "empty-should-skip"},
                        {"id": "m-1", "name": "morn-4090", "price": 48.0, "priceUnit": "day", "sshHost": "m.example", "sshPort": "not-a-port"},
                    ],
                }
            if path == "/api/v1/wallet":
                return 200, {"ok": False, "error": "wallet service unavailable"}
            return 404, {"ok": False, "error": "not found"}

        srv = _RealCloudStubServer(_handler)
        try:
            prov = MornAIProvider(token="tok", base_url=srv.base_url)
            self.assertFalse(prov.capabilities["billing"])
            res = prov.list_instances()
            self.assertEqual(len(res["instances"]), 1)
            self.assertEqual(res["instances"][0]["id"], "m-1")
            self.assertEqual(res["instances"][0]["hourlyPrice"], 2.0)
            self.assertEqual(res["instances"][0]["ssh"]["port"], 22)

            with self.assertRaises(RuntimeError):
                prov.get_wallet()
        finally:
            srv.close()


if __name__ == "__main__":
    unittest.main()
