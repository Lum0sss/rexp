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

    def test_scnet_get_transient_retry_and_non_idempotent_no_retry(self) -> None:
        base_exp = int(time.time() * 1000) + 3_600_000
        valid_jwt_101 = _make_jwt(base_exp)
        valid_jwt_202 = _make_jwt(base_exp + 1_000)
        shutdown_ev = threading.Event()
        counts = {
            "center_101": 0,
            "list_101": 0,
            "list_202": 0,
            "post_stop": 0,
            "delete_job": 0,
        }
        modes = {
            "list_101": "timeout_once",
            "post_stop": "disconnect",
            "delete_job": "status_503",
        }
        lock = threading.Lock()
        server_box: list[ThreadingHTTPServer] = []

        class _FlakyScnetHandler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _send_json(self, status: int, payload: dict) -> None:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _handle(self) -> None:
                cl = int(self.headers.get("Content-Length") or "0")
                if cl > 0:
                    self.rfile.read(cl)
                parsed = urlsplit(self.path)
                path = parsed.path
                tok = self.headers.get("token") or ""
                base_url = f"http://127.0.0.1:{server_box[0].server_port}"

                if path == "/api/user/v3/tokens" and self.command == "POST":
                    self._send_json(
                        200,
                        {
                            "code": "0",
                            "data": [
                                {"clusterId": "101", "clusterName": "region-a", "token": valid_jwt_101},
                                {"clusterId": "202", "clusterName": "region-b", "token": valid_jwt_202},
                            ],
                        },
                    )
                    return

                if path == "/ac/openapi/v2/center" and self.command == "GET":
                    if tok == valid_jwt_101:
                        with lock:
                            counts["center_101"] += 1
                            attempt = counts["center_101"]
                        if attempt == 1:
                            # Abruptly drop TCP socket -> client sees http.client.RemoteDisconnected
                            self.close_connection = True
                            return
                        self._send_json(
                            200,
                            {
                                "code": "0",
                                "data": {
                                    "name": "center-101",
                                    "aiUrls": [{"enable": True, "url": f"{base_url}/r101"}],
                                    "hpcUrls": [{"enable": True, "url": f"{base_url}/r101"}],
                                    "clusterUserInfo": {"clusterUserName": "u-alice"},
                                },
                            },
                        )
                        return
                    self._send_json(
                        200,
                        {
                            "code": "0",
                            "data": {
                                "name": "center-202",
                                "aiUrls": [{"enable": True, "url": f"{base_url}/r202"}],
                            },
                        },
                    )
                    return

                if path == "/r101/ai/openapi/v2/notebook/list" and self.command == "GET":
                    with lock:
                        counts["list_101"] += 1
                        attempt = counts["list_101"]
                        mode = modes["list_101"]
                    if mode == "timeout_once" and attempt == 1:
                        shutdown_ev.wait(timeout=0.9)
                        return
                    if mode == "timeout_always":
                        shutdown_ev.wait(timeout=0.9)
                        return
                    if mode == "status_503_once" and attempt == 1:
                        self._send_json(503, {"code": "503", "msg": "transient unavailable"})
                        return
                    self._send_json(
                        200,
                        {
                            "code": "0",
                            "data": {
                                "total": 1,
                                "records": [
                                    {
                                        "id": "nb-101",
                                        "notebookName": "dcu-101",
                                        "notebookStatus": "Running",
                                        "acceleratorMode": "BW1000",
                                        "acceleratorNumber": 2,
                                    }
                                ],
                            },
                        },
                    )
                    return

                if path == "/r202/ai/openapi/v2/notebook/list" and self.command == "GET":
                    with lock:
                        counts["list_202"] += 1
                    self._send_json(
                        200,
                        {
                            "code": "0",
                            "data": {
                                "total": 1,
                                "records": [
                                    {
                                        "id": "nb-202",
                                        "notebookName": "dcu-202",
                                        "notebookStatus": "Running",
                                        "acceleratorMode": "BW1000",
                                        "acceleratorNumber": 1,
                                    }
                                ],
                            },
                        },
                    )
                    return

                if path == "/r101/ai/openapi/v2/notebook/actions/stop" and self.command == "POST":
                    with lock:
                        counts["post_stop"] += 1
                        mode = modes["post_stop"]
                    if mode == "disconnect":
                        self.close_connection = True
                        return
                    if mode == "timeout":
                        shutdown_ev.wait(timeout=0.9)
                        return
                    self._send_json(503, {"code": "503", "msg": "gateway error"})
                    return

                if path == "/r101/hpc/openapi/v2/jobs" and self.command == "DELETE":
                    with lock:
                        counts["delete_job"] += 1
                        mode = modes["delete_job"]
                    if mode == "disconnect":
                        self.close_connection = True
                        return
                    self._send_json(503, {"code": "503", "msg": "transient unavailable"})
                    return

                self._send_json(404, {"code": "404", "msg": "not found"})

            do_GET = _handle
            do_POST = _handle
            do_DELETE = _handle

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _FlakyScnetHandler)
        server_box.append(srv)
        base_url = f"http://127.0.0.1:{srv.server_port}"
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            prov = SCNetProvider(
                user="u-alice",
                access_key="AK-TEST",
                secret_key="SK-TEST",
                api_base=base_url,
                www_base=base_url,
                timeout_s=0.35,
                get_retries=1,
                retry_backoff_s=0.05,
            )

            # 1. GET transient RemoteDisconnected (center_101) AND GET transient timeout (list_101)
            # BOTH retry once and succeed!
            res1 = prov.list_instances()
            self.assertEqual({i["id"] for i in res1["instances"]}, {"nb-101", "nb-202"})
            self.assertNotIn("regionErrors", res1)
            self.assertEqual(counts["center_101"], 2)
            self.assertEqual(counts["list_101"], 2)

            # 2. GET transient HTTP 503 retries once and succeeds!
            counts["list_101"] = 0
            modes["list_101"] = "status_503_once"
            res_503 = prov.list_instances()
            self.assertEqual({i["id"] for i in res_503["instances"]}, {"nb-101", "nb-202"})
            self.assertEqual(counts["list_101"], 2)

            # 3. Persistent timeout on region 101 records clean RuntimeError in regionErrors (NO 502 crash)
            # while region 202 still returns its healthy instance!
            counts["list_101"] = 0
            modes["list_101"] = "timeout_always"
            res_partial = prov.list_instances()
            self.assertEqual([i["id"] for i in res_partial["instances"]], ["nb-202"])
            self.assertEqual(counts["list_101"], 2)  # 1 initial + 1 retry
            self.assertIn("101", res_partial.get("regionErrors") or {})
            self.assertIn("timeout", res_partial["regionErrors"]["101"].lower())

            # 4. Non-idempotent POST MUST NEVER retry on RemoteDisconnected, timeout, or 503!
            for post_mode in ("disconnect", "timeout", "status_503"):
                counts["post_stop"] = 0
                modes["post_stop"] = post_mode
                with self.assertRaises(RuntimeError):
                    prov.power_action("nb-101", "off", cluster_id="101")
                self.assertEqual(counts["post_stop"], 1, f"POST must NEVER retry on {post_mode}")

            # 5. Non-idempotent DELETE MUST NEVER retry on 503 or RemoteDisconnected!
            for del_mode in ("status_503", "disconnect"):
                counts["delete_job"] = 0
                modes["delete_job"] = del_mode
                with self.assertRaises(RuntimeError):
                    prov.cancel_hpc_job("101", "jm-1", "9001")
                self.assertEqual(counts["delete_job"], 1, f"DELETE must NEVER retry on {del_mode}")
        finally:
            shutdown_ev.set()
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=3.0)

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
