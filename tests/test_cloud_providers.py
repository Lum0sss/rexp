"""Unit tests for AutoDL, SCNet, and MornAI lightweight stdlib cloud providers."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
import unittest
from unittest import mock

from rexp.hub.plugins.providers.autodl import AutoDLProvider
from rexp.hub.plugins.providers.mornai import MornAIProvider
from rexp.hub.plugins.providers.scnet import SCNetProvider, sign_scnet_request


def _make_fake_jwt(expire_ms: int) -> str:
    hdr = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode().rstrip("=")
    payload = base64.urlsafe_b64encode(json.dumps({"expireTime": expire_ms}).encode()).decode().rstrip("=")
    return f"{hdr}.{payload}.sig"


class TestCloudProviders(unittest.TestCase):
    def test_unconfigured_providers_degrade_gracefully_with_zero_errors(self):
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("AUTODL_", "SCNET_", "MORNAI_"))
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            for prov in (AutoDLProvider(), SCNetProvider(), MornAIProvider()):
                with self.subTest(provider=prov.id):
                    self.assertFalse(prov.is_configured())
                    st = prov.provider_status()
                    self.assertFalse(st["configured"])
                    res = prov.list_instances()
                    self.assertFalse(res["configured"])
                    self.assertEqual(res["instances"], [])

    def test_autodl_provider_requests_redaction_and_power_actions(self):
        calls: list[tuple[str, str, dict, object]] = []

        def fake_http(url, *, method="GET", headers=None, body=None, timeout_s=15.0):
            calls.append((method, url, dict(headers or {}), body))
            if url.endswith("/api/v1/instance"):
                return {
                    "code": "Success",
                    "data": {
                        "list": [
                            {
                                "uuid": "inst-1",
                                "machine_alias": "west-4090",
                                "region_name": "westDC3",
                                "status": "running",
                                "gpu_name": "RTX 4090",
                                "req_gpu_amount": 1,
                                "payg_price": 80,  # 0.08 CNY/hr in milli-CNY (verifies no >100 bug!)
                                "proxy_host": "connect.example.invalid",
                                "ssh_port": 27395,
                                "root_password": "TOP_SECRET_PASSWORD_DO_NOT_LEAK",
                                "start_mode": "normal",
                                "machine_id": "m-9",
                            }
                        ]
                    },
                }
            if url.endswith("/api/v1/dev/instance/pro/list"):
                return {
                    "code": "Success",
                    "data": {
                        "list": [
                            {
                                "instance_uuid": "pro-1",
                                "name": "pro-5090",
                                "data_center": "beijingDC2",
                                "status": "running",
                                "gpu_name": "RTX 5090",
                                "gpu_count": 1,
                            }
                        ]
                    },
                }
            if url.endswith("/api/v1/wallet"):
                return {"code": "Success", "data": {"assets": 125500}}
            if "/api/v1/dev/instance/pro/status?" in url:
                return {"code": "Success", "data": {"status": "running"}}
            return {"code": "Success", "data": {"ok": True}}

        prov = AutoDLProvider(web_token="dummy-web-tok", dev_token="dummy-dev-tok", http_client=fake_http)
        self.assertTrue(prov.is_configured())

        inst_res = prov.list_instances()
        self.assertTrue(inst_res["configured"])
        # Both web standard + dev pro instances must be merged!
        self.assertEqual([i["id"] for i in inst_res["instances"]], ["inst-1", "pro-1"])
        item = inst_res["instances"][0]
        self.assertEqual(item["hourlyPrice"], 0.08)
        self.assertTrue(item["ssh"]["hasPassword"])
        # Raw root_password must NEVER appear in serialized response!
        self.assertNotIn("TOP_SECRET_PASSWORD_DO_NOT_LEAK", json.dumps(inst_res))
        # AppVersion header must be sent on www web API
        self.assertEqual(calls[0][2].get("AppVersion"), "0.0.0")
        self.assertEqual(calls[0][2].get("Authorization"), "dummy-web-tok")

        wallet = prov.get_wallet()
        self.assertEqual(wallet["balance"], 125.5)

        # Pro status must pass instance_uuid in query string, NOT request body!
        pro_st = prov.get_pro_status("pro-uuid-1")
        self.assertTrue(pro_st["configured"])
        self.assertIn("instance_uuid=pro-uuid-1", calls[-1][1])
        self.assertEqual(calls[-1][0], "GET")
        self.assertIsNone(calls[-1][3])

        # Non-GPU power on sends payload="non_gpu"
        prov.power_action("inst-1", "non_gpu")
        self.assertEqual(calls[-1][3], {"instance_uuid": "inst-1", "payload": "non_gpu"})

        prov.power_action("inst-1", "off")
        self.assertTrue(calls[-1][1].endswith("/api/v1/instance/power_off"))

        prov.power_action("inst-1", "release")
        self.assertTrue(calls[-1][1].endswith("/api/v1/instance/release"))

    def test_scnet_signature_center_normalization_and_notebook_lifecycle(self):
        expected_msg = '{"accessKey":"ak123","timestamp":"1700000000","user":"alice"}'
        expected_sig = hmac.new(b"sk456", expected_msg.encode("utf-8"), hashlib.sha256).hexdigest()
        self.assertEqual(sign_scnet_request("ak123", "sk456", "alice", 1700000000), expected_sig)

        future_ms = int((time.time() + 7200) * 1000)
        tok_plat = _make_fake_jwt(future_ms)
        tok_reg = _make_fake_jwt(future_ms)
        calls: list[tuple[str, str, dict, object]] = []

        def fake_http(url, *, method="GET", headers=None, body=None, timeout_s=20.0):
            calls.append((method, url, dict(headers or {}), body))
            if url.endswith("/api/user/v3/tokens"):
                return {
                    "code": "0",
                    "data": [
                        {"clusterId": "0", "token": tok_plat},
                        {"clusterId": "11", "clusterName": "Cluster-East", "token": tok_reg},
                    ],
                }
            if url.endswith("/ac/openapi/v2/center"):
                return {
                    "code": "0",
                    "data": {
                        "name": "Cluster-East",
                        # Trailing `/ai` must be normalized without duplicating `/ai/ai/...`
                        "aiUrls": [{"enable": "true", "url": "https://east.scnet.cn/ai"}],
                        "hpcUrls": [{"enable": "true", "url": "https://east.scnet.cn/hpc"}],
                    },
                }
            if "/ai/openapi/v2/notebook/list" in url:
                return {
                    "code": "0",
                    "data": {
                        "total": 1,
                        "records": [
                            {
                                "id": "nb-1",
                                "notebookName": "bw1-eval",
                                "notebookStatus": "Running",
                                "acceleratorMode": "BW-1",
                                "acceleratorNumber": 4,
                                "resourceGroupCode": "rg-bw1",
                            }
                        ],
                    },
                }
            if "/ai/openapi/v2/notebook/detail" in url:
                return {
                    "code": "0",
                    "data": {
                        "sshUrl": "ssh://example.invalid:2222",
                        "serviceIp": "198.51.100.20",
                        "node": "dcu-node-1",
                        "sshPassword": "SUPER_SECRET_SCNET_PASSWORD",
                    },
                }
            return {"code": "0", "data": True}

        prov = SCNetProvider(user="alice", access_key="ak123", secret_key="sk456", http_client=fake_http)
        res = prov.list_instances()
        self.assertTrue(res["configured"])
        self.assertEqual(len(res["instances"]), 1)
        self.assertEqual(res["instances"][0]["id"], "nb-1")
        # Ensure normalized `/ai/openapi/v2/...` (never `/ai/ai/openapi/v2/...`)
        list_urls = [u for _, u, _, _ in calls if "notebook/list" in u]
        self.assertEqual(list_urls[0], "https://east.scnet.cn/ai/openapi/v2/notebook/list?size=100&page=1")

        # SSH detail redacts password
        ssh_info = prov.get_ssh_info("nb-1", cluster_id="11")
        self.assertTrue(ssh_info["ssh"]["hasPassword"])
        self.assertNotIn("SUPER_SECRET_SCNET_PASSWORD", json.dumps(ssh_info))

        # Start uses www.scnet.cn; stop & release use aiUrls
        prov.power_action("nb-1", "on", cluster_id="11")
        self.assertEqual(calls[-1][1], "https://www.scnet.cn/ac/openapi/v2/notebook/actions/start")

        prov.power_action("nb-1", "off", cluster_id="11")
        self.assertEqual(calls[-1][1], "https://east.scnet.cn/ai/openapi/v2/notebook/actions/stop")

        prov.power_action("nb-1", "release", cluster_id="11")
        self.assertEqual(calls[-1][1], "https://east.scnet.cn/ai/openapi/v2/notebook/actions/release")

    def test_mornai_provider_dual_pricing_and_power(self):
        def fake_http(url, *, method="GET", headers=None, body=None, timeout_s=15.0):
            if url.endswith("/api/v1/instances"):
                return {
                    "code": 0,
                    "data": [
                        {"id": "m-1", "name": "morn-4090", "status": "running", "gpuName": "RTX 4090", "gpuCount": 1, "price": 48.0, "priceUnit": "day"}
                    ],
                }
            if url.endswith("/api/v1/wallet"):
                return {"code": 0, "data": {"balance": 88.5}}
            return {"code": 0, "data": {"ok": True}}

        prov = MornAIProvider(token="dummy-morn-tok", http_client=fake_http)
        res = prov.list_instances()
        self.assertEqual(res["instances"][0]["hourlyPrice"], 2.0)  # 48 / 24
        self.assertEqual(prov.get_wallet()["balance"], 88.5)
        self.assertTrue(prov.power_action("m-1", "off")["ok"])
        with self.assertRaises(ValueError):
            prov.power_action("../admin/delete", "off")

    def test_scnet_partial_region_failure_tolerance_and_cluster_validation(self):
        future_ms = int((time.time() + 7200) * 1000)
        tok_ok = _make_fake_jwt(future_ms)
        tok_bad = _make_fake_jwt(future_ms + 1000)

        def fake_http(url, *, method="GET", headers=None, body=None, timeout_s=20.0):
            if url.endswith("/api/user/v3/tokens"):
                return {
                    "code": "0",
                    "data": [
                        {"clusterId": "11", "clusterName": "East", "token": tok_ok},
                        {"clusterId": "22", "clusterName": "BrokenRegion", "token": tok_bad},
                    ],
                }
            if url.endswith("/ac/openapi/v2/center"):
                if (headers or {}).get("token") == tok_bad:
                    # Region 22 has no aiUrls -> must be skipped gracefully without failing region 11
                    return {"code": "0", "data": {"name": "BrokenRegion", "aiUrls": []}}
                return {"code": "0", "data": {"name": "East", "aiUrls": [{"enable": "true", "url": "https://east.scnet.cn"}]}}
            if "/notebook/list" in url:
                return {"code": "0", "data": {"total": 1, "records": [{"id": "nb-ok", "notebookName": "ok", "notebookStatus": "Running"}]}}
            return {"code": "0", "data": True}

        prov = SCNetProvider(user="alice", access_key="ak", secret_key="sk", http_client=fake_http)
        res = prov.list_instances()
        self.assertEqual([i["id"] for i in res["instances"]], ["nb-ok"])
        self.assertIn("22", res.get("regionErrors", {}))
        with self.assertRaises(ValueError):
            prov.power_action("nb-ok", "off", cluster_id="bad;cluster")


if __name__ == "__main__":
    unittest.main()
