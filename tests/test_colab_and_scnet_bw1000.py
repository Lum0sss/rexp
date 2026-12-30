"""Real end-to-end tests (ZERO unittest.mock) for Iteration B:
1. Google Colab Provider & Scheduler + ColabModulePlugin REST routes (real fake `colab` CLI script + real SQLite).
2. Hygon DCU (BW1000 / gfx936) & ROCm SMI Collector (`hy-smi --json` / `rocm-smi --json` + real SshRunner + TelemetryStore).
3. SCNet HPC/Slurm & `efile` extensions over a real local HTTP server (including BW1000 `ppn >= 15` OOM guard).
"""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import time
from typing import Any
import unittest
from urllib.parse import parse_qs, urlsplit

from rexp.hub.kernel.app import create_hub_kernel
from rexp.hub.kernel.contracts import AuthContext
from rexp.hub.kernel.event_bus import EventBus
from rexp.hub.kernel.host import PluginContext, PluginHost, RouteError, Router
from rexp.hub.kernel.protocols import CollectorPlugin, ModulePlugin, ProviderPlugin
from rexp.hub.kernel.registry import PluginRegistry
from rexp.hub.kernel.ssh_runner import SshRunner
from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.collectors.hygon_dcu import (
    HygonDcuCollector,
    build_hygon_smi_command,
    parse_hygon_smi_json,
    parse_hygon_smi_output,
)
from rexp.hub.plugins.modules.ai_mcp import AiMcpModulePlugin, MCP_TOOL_SPECS, execute_mcp_tool
from rexp.hub.plugins.modules.cloud import CloudModulePlugin
from rexp.hub.plugins.modules.colab import (
    ColabConcurrencyError,
    ColabForbiddenPathError,
    ColabModulePlugin,
    ColabScheduler,
)
from rexp.hub.plugins.providers.colab import (
    ColabGuardError,
    ColabProvider,
    validate_proxy_url,
)
from rexp.hub.plugins.providers.mock import MockProvider
from rexp.hub.plugins.providers.scnet import (
    BW1000_MIN_PPN,
    SCNetProvider,
    _is_bw1000_target,
    sign_scnet_request,
)

# ---------------------------------------------------------------------------
# Real fake `colab` CLI executable script (backed by per-account JSON state)
# ---------------------------------------------------------------------------

_FAKE_COLAB_CLI_SOURCE = r'''#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys
import time


def _cfg_dir() -> Path:
    raw = os.environ.get("COLAB_CONFIG_DIR") or os.environ.get("XDG_CONFIG_HOME")
    if not raw:
        raise SystemExit("missing COLAB_CONFIG_DIR")
    p = Path(raw)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _log_invocation(cfg: Path, payload: dict) -> None:
    log_file = cfg / "invocations.jsonl"
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _load_sessions(cfg: Path) -> dict:
    sf = cfg / "sessions_state.json"
    if not sf.exists():
        return {}
    return json.loads(sf.read_text(encoding="utf-8"))


def _save_sessions(cfg: Path, data: dict) -> None:
    sf = cfg / "sessions_state.json"
    sf.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    cfg = _cfg_dir()
    args = sys.argv[1:]
    started_ms = int(time.time() * 1000)
    if not args:
        sys.stderr.write("missing subcommand\n")
        return 2

    sub = args[0]
    rest = args[1:]

    # Simulate legacy CLI that rejects `--json` when `plain_text_mode` flag file exists
    if (cfg / "plain_text_mode").exists() and "--json" in rest:
        sys.stderr.write("error: unrecognized option '--json'\n")
        return 2

    record = {
        "sub": sub,
        "argv": args,
        "account": os.environ.get("COLAB_ACCOUNT", ""),
        "xdg": os.environ.get("XDG_CONFIG_HOME", ""),
        "httpProxy": os.environ.get("HTTP_PROXY", ""),
        "httpsProxy": os.environ.get("HTTPS_PROXY", ""),
        "allProxy": os.environ.get("ALL_PROXY", ""),
        "startedAtMs": started_ms,
    }

    rc = 0
    if sub == "usage":
        usage_file = cfg / "usage.json"
        usage = json.loads(usage_file.read_text(encoding="utf-8")) if usage_file.exists() else {
            "ccuBalance": 100.0,
            "burnRatePerHour": 2.0,
            "tier": "Pro",
        }
        if (cfg / "plain_text_mode").exists():
            print(f"Tier: {usage.get('tier', 'Pro')}")
            print(f"Compute units balance: {usage.get('ccuBalance')}")
            print(f"Burn rate: {usage.get('burnRatePerHour')} CCU/hr")
        else:
            print(json.dumps(usage))

    elif sub == "sessions":
        sessions = _load_sessions(cfg)
        active = list(sessions.values())
        if (cfg / "plain_text_mode").exists():
            print("NAME   GPU   STATUS")
            for s in active:
                print(f"{s['name']}   {s.get('gpu') or 'CPU'}   {s.get('status', 'running')}")
        else:
            print(json.dumps({"sessions": active}))

    elif sub == "new":
        delay_file = cfg / "new_delay_s"
        if delay_file.exists():
            try:
                delay_val = float(delay_file.read_text(encoding="utf-8").strip())
                if delay_val > 0:
                    time.sleep(delay_val)
            except ValueError:
                pass
        name = None
        gpu = None
        tpu = None
        high_mem = False
        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok in ("-s", "--session") and i + 1 < len(rest):
                name = rest[i + 1]
                i += 2
            elif tok == "--gpu" and i + 1 < len(rest):
                gpu = rest[i + 1]
                i += 2
            elif tok == "--tpu" and i + 1 < len(rest):
                tpu = rest[i + 1]
                i += 2
            elif tok == "--high-mem":
                high_mem = True
                i += 1
            else:
                i += 1
        sessions = _load_sessions(cfg)
        name = name or f"sess-{len(sessions) + 1}"
        entry = {
            "name": name,
            "gpu": gpu,
            "tpu": tpu,
            "highMem": high_mem,
            "status": "running",
            "runtimeId": f"rt-{name}",
        }
        sessions[name] = entry
        _save_sessions(cfg, sessions)
        print(json.dumps(entry))

    elif sub == "stop":
        if (cfg / "fail_stop").exists():
            sys.stderr.write("simulated colab stop failure\n")
            rc = 1
        else:
            name = None
            for i, tok in enumerate(rest):
                if tok in ("-s", "--session") and i + 1 < len(rest):
                    name = rest[i + 1]
                    break
            sessions = _load_sessions(cfg)
            if not name or name not in sessions:
                sys.stderr.write(f"session not found: {name}\n")
                rc = 1
            else:
                sessions.pop(name, None)
                _save_sessions(cfg, sessions)
                print(json.dumps({"stopped": name}))

    elif sub == "run":
        gpu = None
        script_path = None
        script_args = []
        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok == "--":
                if i + 1 < len(rest):
                    script_path = rest[i + 1]
                    script_args = rest[i + 2 :]
                break
            if tok in ("-s", "--session", "--gpu", "--tpu") and i + 1 < len(rest):
                if tok == "--gpu":
                    gpu = rest[i + 1]
                i += 2
            elif tok == "--high-mem":
                i += 1
            else:
                script_path = tok
                script_args = rest[i + 1 :]
                break
        sleep_s = 0.0
        fail_code = 0
        for j, a in enumerate(script_args):
            if a == "--sleep" and j + 1 < len(script_args):
                sleep_s = float(script_args[j + 1])
            elif a == "--exit-code" and j + 1 < len(script_args):
                fail_code = int(script_args[j + 1])
        body = Path(script_path).read_text(encoding="utf-8").strip() if script_path and Path(script_path).is_file() else ""
        print(
            f"EPHEMERAL_START acct={os.environ.get('COLAB_ACCOUNT')} gpu={gpu} "
            f"proxy={os.environ.get('HTTPS_PROXY', '')} script={Path(script_path).name if script_path else ''}",
            flush=True,
        )
        if body:
            print(f"SCRIPT_BODY={body}", flush=True)
        if sleep_s > 0:
            time.sleep(sleep_s)
        print(f"EPHEMERAL_DONE args={' '.join(script_args)}", flush=True)
        rc = fail_code

    elif sub == "ssh":
        sess_name = None
        cmd_tokens = []
        if "--" in rest:
            sep = rest.index("--")
            head = rest[:sep]
            cmd_tokens = rest[sep + 1 :]
        else:
            head = rest
        for i, tok in enumerate(head):
            if tok in ("-s", "--session") and i + 1 < len(head):
                sess_name = head[i + 1]
                break
        sessions = _load_sessions(cfg)
        if not sess_name or sess_name not in sessions:
            sys.stderr.write(f"ssh target session not running: {sess_name}\n")
            rc = 1
        else:
            cmd_str = " ".join(cmd_tokens)
            print(
                f"POOLED_SSH_START session={sess_name} acct={os.environ.get('COLAB_ACCOUNT')} cmd={cmd_str}",
                flush=True,
            )
            if len(cmd_tokens) >= 2 and cmd_tokens[0] == "sleep":
                time.sleep(float(cmd_tokens[1]))
            print(f"POOLED_SSH_DONE session={sess_name}", flush=True)
    else:
        sys.stderr.write(f"unknown subcommand: {sub}\n")
        rc = 2

    record["endedAtMs"] = int(time.time() * 1000)
    record["rc"] = rc
    _log_invocation(cfg, record)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _write_fake_colab_cli(tmp_dir: Path) -> Path:
    cli_path = tmp_dir / "fake_colab_cli.py"
    cli_path.write_text(_FAKE_COLAB_CLI_SOURCE, encoding="utf-8")
    if os.name != "nt":
        cli_path.chmod(cli_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return cli_path


def _write_oauth_token(cfg_dir: Path, *, ccu_balance: float = 100.0, burn_rate: float = 2.0, tier: str = "Pro") -> None:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "token.json").write_text(json.dumps({"access_token": "test-local-token"}), encoding="utf-8")
    (cfg_dir / "usage.json").write_text(
        json.dumps({"ccuBalance": ccu_balance, "burnRatePerHour": burn_rate, "tier": tier}),
        encoding="utf-8",
    )


def _read_invocations(cfg_dir: Path) -> list[dict]:
    path = cfg_dir / "invocations.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _make_jwt(expire_ms: int) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode().rstrip("=")
    payload = base64.urlsafe_b64encode(json.dumps({"expireTime": expire_ms}).encode()).decode().rstrip("=")
    return f"{header}.{payload}.sig"


class _RealLocalHttpServer:
    """Real loopback HTTP server for zero-mock SCNet OpenAPI v2 integration tests."""

    def __init__(self, handler_fn) -> None:
        self._handler_fn = handler_fn

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def _handle(self) -> None:
                parsed = urlsplit(self.path)
                query = {k: v[0] if len(v) == 1 else v for k, v in parse_qs(parsed.query).items()}
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else ""
                ctype = str(self.headers.get("Content-Type") or "").lower()
                if not raw.strip():
                    body = None
                elif "application/x-www-form-urlencoded" in ctype:
                    body = {k: v[0] if len(v) == 1 else v for k, v in parse_qs(raw).items()}
                else:
                    body = json.loads(raw)
                status, resp = handler_fn(self.command, parsed.path, query, dict(self.headers), body)
                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            do_GET = _handle
            do_POST = _handle
            do_DELETE = _handle

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _admin_user() -> AuthContext:
    return AuthContext(
        user_id="test-admin",
        name="Test Admin",
        email="admin@example.local",
        groups=("admin",),
        role="admin",
        strategy="test",
        authenticated=True,
    )


def _viewer_user() -> AuthContext:
    return AuthContext(
        user_id="test-viewer",
        name="Test Viewer",
        email="viewer@example.local",
        groups=("viewer",),
        role="viewer",
        strategy="test",
        authenticated=True,
    )


def _writer_user(user_id: str) -> AuthContext:
    return AuthContext(
        user_id=user_id,
        name=user_id,
        email=f"{user_id}@example.local",
        groups=("researchers",),
        role="writer",
        strategy="test",
        authenticated=True,
    )


# ---------------------------------------------------------------------------
# Suite 1: Google Colab Provider, Scheduler & ModulePlugin Router Tests
# ---------------------------------------------------------------------------


class TestColabProviderAndModuleRealCli(unittest.TestCase):
    def test_kernel_protocol_conformance(self) -> None:
        self.assertIsInstance(ColabProvider(), ProviderPlugin)
        self.assertIsInstance(ColabModulePlugin(), ModulePlugin)
        self.assertIsInstance(HygonDcuCollector(), CollectorPlugin)
        self.assertIsInstance(SCNetProvider(), ProviderPlugin)

    def test_graceful_fallback_when_cli_or_oauth_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            missing_bin = str(tmp_path / "does-not-exist-colab")
            empty_cfg = tmp_path / "acct-empty"
            empty_cfg.mkdir()

            # 1. CLI missing
            prov_missing = ColabProvider(binary=missing_bin, config_dir=empty_cfg)
            st = prov_missing.provider_status()
            self.assertFalse(st["cliAvailable"])
            self.assertFalse(st["configured"])
            sess = prov_missing.list_sessions()
            self.assertFalse(sess["configured"])
            self.assertFalse(sess["cliAvailable"])
            self.assertEqual(sess["sessions"], [])
            usage = prov_missing.get_usage()
            self.assertFalse(usage["configured"])
            self.assertFalse(usage["cliAvailable"])

            # 2. CLI present, OAuth token absent
            cli_path = _write_fake_colab_cli(tmp_path)
            prov_no_token = ColabProvider(binary=str(cli_path), config_dir=empty_cfg)
            st2 = prov_no_token.provider_status()
            self.assertTrue(st2["cliAvailable"])
            self.assertFalse(st2["configured"])
            self.assertEqual(prov_no_token.list_sessions()["configured"], False)

            # 3. Token written -> configured becomes True
            _write_oauth_token(empty_cfg, ccu_balance=42.5, burn_rate=1.25)
            st3 = prov_no_token.provider_status()
            self.assertTrue(st3["cliAvailable"])
            self.assertTrue(st3["configured"])

    def test_multi_account_proxy_sessions_usage_plain_fallback_and_ssh_proxy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cli_path = _write_fake_colab_cli(tmp_path)
            cfg_a = tmp_path / "acct-a"
            cfg_b = tmp_path / "acct-b"
            _write_oauth_token(cfg_a, ccu_balance=80.0, burn_rate=2.0, tier="Pro+")
            _write_oauth_token(cfg_b, ccu_balance=35.0, burn_rate=1.75, tier="Pro")
            # Force account B to simulate an older CLI without `--json`
            (cfg_b / "plain_text_mode").write_text("1", encoding="utf-8")

            prov = ColabProvider(
                binary=str(cli_path),
                proxy_url="http://127.0.0.1:10808",
                default_account="acct-a",
                accounts={
                    "acct-a": {
                        "configDir": str(cfg_a),
                        "proxyUrl": "http://127.0.0.1:10808",
                        "maxConcurrency": 1,
                    },
                    "acct-b": {
                        "configDir": str(cfg_b),
                        "proxyUrl": "socks5h://127.0.0.1:10809",
                        "maxConcurrency": 2,
                    },
                },
            )

            st = prov.provider_status()
            self.assertTrue(st["configured"])
            self.assertTrue(st["proxyConfigured"])
            self.assertEqual(st["proxyUrl"], "http://127.0.0.1:10808")
            self.assertEqual({a["name"] for a in st["accounts"]}, {"acct-a", "acct-b"})

            # Usage on JSON account A and plain-text fallback account B
            u_a = prov.get_usage(account="acct-a")
            self.assertEqual(u_a["ccuBalance"], 80.0)
            self.assertEqual(u_a["burnRatePerHour"], 2.0)
            self.assertEqual(u_a["estimatedHoursRemaining"], 40.0)
            self.assertEqual(u_a["tier"], "Pro+")

            u_b = prov.get_usage(account="acct-b")
            self.assertEqual(u_b["ccuBalance"], 35.0)
            self.assertEqual(u_b["burnRatePerHour"], 1.75)
            self.assertEqual(u_b["estimatedHoursRemaining"], 20.0)
            self.assertEqual(u_b["tier"], "Pro")

            # Create sessions on both accounts and inspect isolated listing
            c_a = prov.create_session("train-a", gpu="T4", high_mem=True, account="acct-a")
            self.assertTrue(c_a["ok"])
            self.assertIn("ssh --proxy-mode -s train-a", c_a["sshProxyCommand"])
            self.assertIn("HTTP_PROXY=http://127.0.0.1:10808", c_a["sshProxyCommand"])

            c_b = prov.create_session("eval-b", gpu="L4", account="acct-b")
            self.assertTrue(c_b["ok"])
            self.assertIn("socks5h://127.0.0.1:10809", c_b["sshProxyCommand"])

            all_sess = prov.list_sessions()
            self.assertTrue(all_sess["configured"])
            by_name = {s["name"]: s for s in all_sess["sessions"]}
            self.assertEqual(set(by_name.keys()), {"train-a", "eval-b"})
            self.assertEqual(by_name["train-a"]["account"], "acct-a")
            self.assertEqual(by_name["eval-b"]["account"], "acct-b")

            # Verify real subprocesses received isolated XDG_CONFIG_HOME and proxy env vars
            inv_a = _read_invocations(cfg_a)
            inv_b = _read_invocations(cfg_b)
            self.assertTrue(all(r["httpProxy"] == "http://127.0.0.1:10808" for r in inv_a))
            self.assertTrue(all(r["httpsProxy"] == "http://127.0.0.1:10808" for r in inv_a))
            self.assertTrue(all(r["allProxy"] == "http://127.0.0.1:10808" for r in inv_a))
            self.assertTrue(all(r["xdg"] == str(cfg_a) for r in inv_a))
            self.assertTrue(all(r["httpsProxy"] == "socks5h://127.0.0.1:10809" for r in inv_b))
            self.assertTrue(all(r["xdg"] == str(cfg_b) for r in inv_b))

            # Stop session
            stop_res = prov.stop_session("train-a", account="acct-a")
            self.assertTrue(stop_res["ok"])
            remaining = prov.list_sessions(account="acct-a")["sessions"]
            self.assertEqual(remaining, [])

    def test_module_router_ephemeral_pooled_idle_autostop_and_sqlite_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cli_path = _write_fake_colab_cli(tmp_path)
            cfg_a = tmp_path / "acct-main"
            _write_oauth_token(cfg_a, ccu_balance=90.0, burn_rate=1.5)
            db_file = tmp_path / "colab_sched.db"
            script_file = tmp_path / "train_step.py"
            script_file.write_text("print('hello-from-colab-ephemeral')\n", encoding="utf-8")

            prov = ColabProvider(
                binary=str(cli_path),
                proxy_url="http://127.0.0.1:10808",
                default_account="main",
                accounts={"main": {"configDir": str(cfg_a), "maxConcurrency": 1}},
            )
            sched = ColabScheduler(
                prov,
                db_path=db_file,
                allowed_script_roots=[tmp_path],
                min_ccu_balance=5.0,
                default_idle_timeout_s=0.18,
                reap_interval_s=0.04,
            )
            try:
                store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
                registry = PluginRegistry(inline_overrides={})
                host = PluginHost(
                    registry=registry,
                    event_bus=EventBus(),
                    store=store,
                    ssh_runner=SshRunner(),
                )
                router = Router()
                host.register_provider(prov, enabled=True)
                module = ColabModulePlugin(provider=prov, scheduler=sched)
                ctx = PluginContext(host, "modules", "colab")
                module.register_routes(router, ctx)

                # 1. GET /api/plugins/colab/status?includeUsage=true
                matched, st = router.dispatch(
                    "GET",
                    "/api/plugins/colab/status",
                    query={"includeUsage": "true"},
                    user=_admin_user(),
                )
                self.assertTrue(matched)
                self.assertTrue(st["configured"])
                self.assertEqual(st["usage"]["ccuBalance"], 90.0)

                # 2. Manual session create/list/stop routes
                _, created = router.dispatch(
                    "POST",
                    "/api/plugins/colab/sessions",
                    body={"name": "manual-s1", "gpu": "T4", "account": "main"},
                    user=_admin_user(),
                )
                self.assertEqual(created["name"], "manual-s1")
                _, listed = router.dispatch("GET", "/api/plugins/colab/sessions", user=_admin_user())
                self.assertIn("manual-s1", [s["name"] for s in listed["sessions"]])
                _, stopped = router.dispatch(
                    "POST",
                    "/api/plugins/colab/sessions/manual-s1/stop",
                    body={"account": "main", "confirm": True},
                    user=_admin_user(),
                )
                self.assertTrue(stopped["ok"])

                # 3. Ephemeral job via `colab run`
                _, sub_eph = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={
                        "mode": "ephemeral",
                        "name": "eph-train",
                        "account": "main",
                        "gpu": "T4",
                        "script": str(script_file),
                        "args": ["--epochs", "2"],
                    },
                    user=_admin_user(),
                )
                eph_id = sub_eph["job"]["jobId"]
                eph_done = sched.wait_for_job(eph_id, timeout_s=15.0)
                self.assertEqual(eph_done["status"], "completed")
                self.assertEqual(eph_done["exitCode"], 0)

                _, eph_logs = router.dispatch(
                    "GET",
                    f"/api/plugins/colab/jobs/{eph_id}/logs",
                    query={"tail": "50"},
                    user=_admin_user(),
                )
                self.assertIn("EPHEMERAL_START", eph_logs["logs"])
                self.assertIn("hello-from-colab-ephemeral", eph_logs["logs"])
                self.assertIn("proxy=http://127.0.0.1:10808", eph_logs["logs"])

                # 4. Pooled jobs via `colab ssh -- <cmd>` + session reuse + idle auto-stop
                _, sub_p1 = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={
                        "mode": "pooled",
                        "name": "pool-job-1",
                        "account": "main",
                        "gpu": "L4",
                        "command": "echo first-pooled-run",
                        "idleTimeoutSeconds": 2.0,
                    },
                    user=_admin_user(),
                )
                p1_done = sched.wait_for_job(sub_p1["job"]["jobId"], timeout_s=15.0)
                self.assertEqual(p1_done["status"], "completed")
                pool_sess_name = p1_done["sessionName"]
                self.assertTrue(pool_sess_name)

                _, sub_p2 = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={
                        "mode": "pooled",
                        "name": "pool-job-2",
                        "account": "main",
                        "gpu": "L4",
                        "command": "echo second-pooled-run",
                        "idleTimeoutSeconds": 0.18,
                    },
                    user=_admin_user(),
                )
                p2_done = sched.wait_for_job(sub_p2["job"]["jobId"], timeout_s=15.0)
                self.assertEqual(p2_done["status"], "completed")
                # Must have reused the exact same pooled session
                self.assertEqual(p2_done["sessionName"], pool_sess_name)

                _, p2_logs = router.dispatch(
                    "GET",
                    f"/api/plugins/colab/jobs/{p2_done['jobId']}/logs",
                    user=_admin_user(),
                )
                self.assertIn(f"POOLED_SSH_START session={pool_sess_name}", p2_logs["logs"])

                # Wait for automatic idle reaper to call `colab stop` on the pooled session
                deadline = time.monotonic() + 5.0
                stopped_seen = False
                while time.monotonic() < deadline:
                    pools = sched.list_pooled_sessions(account="main", include_stopped=True)
                    matched_pool = next((p for p in pools if p["name"] == pool_sess_name), None)
                    if matched_pool and matched_pool["status"] == "stopped":
                        stopped_seen = True
                        break
                    time.sleep(0.04)
                self.assertTrue(stopped_seen, "Idle pooled session was not auto-stopped by reaper")

                invocations = _read_invocations(cfg_a)
                pool_new_calls = [r for r in invocations if r["sub"] == "new" and pool_sess_name in r["argv"]]
                pool_stop_calls = [r for r in invocations if r["sub"] == "stop" and pool_sess_name in r["argv"]]
                self.assertEqual(len(pool_new_calls), 1)
                self.assertEqual(len(pool_stop_calls), 1)

                # GET /api/plugins/colab/jobs returns all 3 completed jobs
                _, jobs_resp = router.dispatch("GET", "/api/plugins/colab/jobs", user=_admin_user())
                self.assertEqual(jobs_resp["total"], 3)
            finally:
                sched.close()
                store.close()

            # 5. Re-open a fresh scheduler on the same SQLite DB to verify persistence
            reopened = ColabScheduler(prov, db_path=db_file, auto_start=False)
            try:
                persisted = reopened.list_jobs(limit=10)
                self.assertEqual(len(persisted), 3)
                re_logs = reopened.get_job_logs(eph_id)
                self.assertIn("hello-from-colab-ephemeral", re_logs["logs"])
            finally:
                reopened.close()

    def test_ccu_guard_concurrency_limit_and_confirm_cancel_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cli_path = _write_fake_colab_cli(tmp_path)
            cfg_ok_a = tmp_path / "acct-ok-a"
            cfg_ok_b = tmp_path / "acct-ok-b"
            cfg_low = tmp_path / "acct-low"
            _write_oauth_token(cfg_ok_a, ccu_balance=60.0, burn_rate=2.0)
            _write_oauth_token(cfg_ok_b, ccu_balance=60.0, burn_rate=2.0)
            _write_oauth_token(cfg_low, ccu_balance=2.5, burn_rate=2.0)

            prov = ColabProvider(
                binary=str(cli_path),
                default_account="acct-a",
                min_ccu_balance=10.0,
                accounts={
                    "acct-a": {"configDir": str(cfg_ok_a), "maxConcurrency": 1},
                    "acct-b": {"configDir": str(cfg_ok_b), "maxConcurrency": 1},
                    "acct-low": {"configDir": str(cfg_low), "maxConcurrency": 1},
                },
            )
            sched = ColabScheduler(prov, db_path=":memory:", min_ccu_balance=10.0, reap_interval_s=0.1)
            store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
            host = PluginHost(
                registry=PluginRegistry(inline_overrides={}),
                event_bus=EventBus(),
                store=store,
                ssh_runner=SshRunner(),
            )
            host.register_provider(prov, enabled=True)
            router = Router()
            ColabModulePlugin(provider=prov, scheduler=sched).register_routes(
                router,
                PluginContext(host, "modules", "colab"),
            )
            try:
                # 1. Viewer role rejected on write endpoints
                with self.assertRaises(RouteError) as viewer_ctx:
                    router.dispatch(
                        "POST",
                        "/api/plugins/colab/jobs/submit",
                        body={"mode": "ephemeral", "command": "print(1)", "account": "acct-a"},
                        user=_viewer_user(),
                    )
                self.assertEqual(viewer_ctx.exception.status, 403)

                # 2. CCU balance guard blocks low-balance account on both session create & job submit
                with self.assertRaises(RouteError) as ccu_sess_ctx:
                    router.dispatch(
                        "POST",
                        "/api/plugins/colab/sessions",
                        body={"name": "low-s1", "gpu": "T4", "account": "acct-low"},
                        user=_admin_user(),
                    )
                self.assertEqual(ccu_sess_ctx.exception.status, 409)
                self.assertEqual(ccu_sess_ctx.exception.code, "CCU_GUARD_REJECTED")

                with self.assertRaises(RouteError) as ccu_job_ctx:
                    router.dispatch(
                        "POST",
                        "/api/plugins/colab/jobs/submit",
                        body={"mode": "ephemeral", "command": "print(1)", "account": "acct-low"},
                        user=_admin_user(),
                    )
                self.assertEqual(ccu_job_ctx.exception.status, 409)
                self.assertEqual(ccu_job_ctx.exception.code, "CCU_GUARD_REJECTED")

                # Direct provider guard also raises ColabGuardError
                with self.assertRaises(ColabGuardError):
                    prov.create_session("blocked", gpu="T4", account="acct-low")

                # 3. Per-account concurrency limit (acct-a limit=1: rejectIfBusy -> 429; queued -> non-overlapping)
                _, j1_resp = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={
                        "mode": "ephemeral",
                        "command": "print('j1')",
                        "args": ["--sleep", "0.35"],
                        "account": "acct-a",
                    },
                    user=_admin_user(),
                )
                j1_id = j1_resp["job"]["jobId"]

                # Hard rejection mode returns HTTP 429
                with self.assertRaises(RouteError) as conc_ctx:
                    router.dispatch(
                        "POST",
                        "/api/plugins/colab/jobs/submit",
                        body={
                            "mode": "ephemeral",
                            "command": "print('j-reject')",
                            "account": "acct-a",
                            "rejectIfBusy": True,
                        },
                        user=_admin_user(),
                    )
                self.assertEqual(conc_ctx.exception.status, 429)
                self.assertEqual(conc_ctx.exception.code, "CONCURRENCY_LIMIT_EXCEEDED")

                # Direct scheduler call with reject_if_busy raises ColabConcurrencyError
                with self.assertRaises(ColabConcurrencyError):
                    sched.submit_job(mode="ephemeral", command="print(0)", account="acct-a", reject_if_busy=True)

                # Queued job on acct-a + parallel job on acct-b
                _, j2_resp = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={
                        "mode": "ephemeral",
                        "command": "print('j2')",
                        "args": ["--sleep", "0.15"],
                        "account": "acct-a",
                    },
                    user=_admin_user(),
                )
                _, jb_resp = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={
                        "mode": "ephemeral",
                        "command": "print('jb')",
                        "args": ["--sleep", "0.10"],
                        "account": "acct-b",
                    },
                    user=_admin_user(),
                )
                j1_done = sched.wait_for_job(j1_id, timeout_s=15.0)
                j2_done = sched.wait_for_job(j2_resp["job"]["jobId"], timeout_s=15.0)
                jb_done = sched.wait_for_job(jb_resp["job"]["jobId"], timeout_s=15.0)
                self.assertEqual(j1_done["status"], "completed")
                self.assertEqual(j2_done["status"], "completed")
                self.assertEqual(jb_done["status"], "completed")

                # Confirm strictly serialized execution on acct-a via CLI invocation timestamps
                run_invs_a = [r for r in _read_invocations(cfg_ok_a) if r["sub"] == "run"]
                self.assertEqual(len(run_invs_a), 2)
                self.assertGreaterEqual(run_invs_a[1]["startedAtMs"], run_invs_a[0]["endedAtMs"])

                # 4. Mandatory `confirm=true` guard on cancel
                _, slow_resp = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={
                        "mode": "ephemeral",
                        "command": "print('long')",
                        "args": ["--sleep", "10.0"],
                        "account": "acct-a",
                    },
                    user=_admin_user(),
                )
                slow_id = slow_resp["job"]["jobId"]

                for bad_body in ({}, {"confirm": False}, {"confirm": "true"}, {"confirm": 1}):
                    with self.assertRaises(RouteError) as c_err:
                        router.dispatch(
                            "POST",
                            f"/api/plugins/colab/jobs/{slow_id}/cancel",
                            body=bad_body,
                            user=_admin_user(),
                        )
                    self.assertEqual(c_err.exception.status, 400)
                    self.assertEqual(c_err.exception.code, "CONFIRMATION_REQUIRED")

                _, cancel_ok = router.dispatch(
                    "POST",
                    f"/api/plugins/colab/jobs/{slow_id}/cancel",
                    body={"confirm": True},
                    user=_admin_user(),
                )
                self.assertTrue(cancel_ok["ok"])
                self.assertEqual(cancel_ok["job"]["status"], "cancelled")
            finally:
                sched.close()
                store.close()


# ---------------------------------------------------------------------------
# Suite 2: Hygon DCU (BW1000 / gfx936) & ROCm SMI Collector Tests
# ---------------------------------------------------------------------------


class TestHygonDcuCollectorBW1000(unittest.TestCase):
    def test_supports_and_command_builder(self) -> None:
        coll = HygonDcuCollector()
        self.assertTrue(coll.supports({"id": "bw1", "accelerator": "dcu", "ssh": {"host": "dcu.local"}}))
        self.assertTrue(coll.supports({"id": "amd1", "accelerator": "amd", "ssh": {"local": True}}))
        self.assertTrue(coll.supports({"id": "rocm1", "accelerator": "rocm", "ssh": {"alias": "rocm-box"}}))
        self.assertFalse(coll.supports({"id": "nv1", "accelerator": "nvidia", "ssh": {"local": True}}))
        self.assertFalse(coll.supports({"id": "cpu1", "accelerator": "dcu", "noGpu": True, "ssh": {"local": True}}))
        self.assertFalse(coll.supports({"id": "nossh", "accelerator": "dcu"}))

        cmd = build_hygon_smi_command()
        self.assertIn("/opt/dtk/env.sh", cmd)
        self.assertIn("/opt/hyhal/bin/hy-smi", cmd)
        self.assertIn("rocm-smi", cmd)
        self.assertIn("--showuse --showmeminfo vram --showtemp --showpower --showpids --json", cmd)

    def test_parse_hy_smi_bw1000_64gb_with_banner_ps_users_and_excluded_gpu(self) -> None:
        bw1000_payload = {
            "card0": {
                "DCU use (%)": "82",
                "VRAM Total Memory (B)": "68719476736",      # 64 GiB = 65536 MiB
                "VRAM Total Used Memory (B)": "21474836480", # 20 GiB = 20480 MiB
                "Temperature (Sensor edge) (C)": "61.5",
                "Average Graphics Package Power (W)": "245.2",
                "Max Graphics Package Power (W)": "350.0",
                "Unique ID": "0x9360bw1000card0",
                "Card series": "BW1000",
                "GFX Version": "gfx936",
            },
            "card1": {
                "DCU use (%)": "0",
                "VRAM Total Memory (B)": "68719476736",
                "VRAM Total Used Memory (B)": "0",
                "Temperature (Sensor junction) (C)": "38.0",
                "Average Graphics Package Power (W)": "42.0",
                "Unique ID": "0x9360bw1000card1",
                "GFX Version": "gfx936",
            },
            "system": {
                "PID42420": "/opt/conda/bin/python3, 1, 21474836480, 0, unknown",
            },
        }
        combined_stdout = (
            "DTK warning: minor sysfs notice\n"
            + json.dumps(bw1000_payload)
            + "\n---REXP-PS---:0\n"
            + "42420 alice\n"
            + "99999 root\n"
        )
        gpus, procs, rc = parse_hygon_smi_output(combined_stdout)
        self.assertEqual(rc, 0)
        self.assertEqual(len(gpus), 2)

        g0, g1 = gpus[0], gpus[1]
        self.assertEqual(g0["index"], 0)
        self.assertEqual(g0["uuid"], "0x9360bw1000card0")
        self.assertEqual(g0["name"], "BW1000")
        self.assertEqual(g0["util"], 82)
        self.assertEqual(g0["memUsedMiB"], 20480)
        self.assertEqual(g0["memTotalMiB"], 65536)
        self.assertEqual(g0["tempC"], 61.5)
        self.assertEqual(g0["powerW"], 245.2)
        self.assertEqual(g0["powerLimitW"], 350.0)
        self.assertEqual(len(g0["processes"]), 1)
        self.assertEqual(g0["processes"][0]["pid"], 42420)
        self.assertEqual(g0["processes"][0]["name"], "python3")
        self.assertEqual(g0["processes"][0]["usedMiB"], 20480)
        self.assertEqual(g0["processes"][0]["user"], "alice")

        # Card 1 had no Card series -> derived friendly BW1000 name from gfx936
        self.assertEqual(g1["name"], "Hygon BW1000 (gfx936)")
        self.assertEqual(g1["memTotalMiB"], 65536)
        self.assertEqual(g1["processes"], [])
        self.assertEqual(len(procs), 1)
        self.assertEqual(procs[0]["gpuUuid"], "0x9360bw1000card0")

        # Shielded excluded GPU emits clean excluded card without processes
        gpus_excl, procs_excl = parse_hygon_smi_json(
            bw1000_payload,
            excluded_gpus=[0],
            excluded_gpu_reasons={"0": "ecc_fault"},
        )
        self.assertTrue(gpus_excl[0]["excluded"])
        self.assertEqual(gpus_excl[0]["excludedReason"], "ecc_fault")
        self.assertEqual(gpus_excl[0]["processes"], [])
        self.assertEqual(procs_excl, [])

    def test_rocm_smi_json_fallback_and_real_local_store_poll(self) -> None:
        rocm_payload = {
            "card0": {
                "GPU use (%)": "45",
                "VRAM Total Memory (B)": "68719476736",
                "VRAM Total Used Memory (B)": "10737418240",  # 10 GiB = 10240 MiB
                "Temperature (Sensor edge) (C)": "54.0",
                "Current Socket Graphics Package Power (W)": "160.0",
                "Unique ID": "0xamd-rocm-0",
                "Card model": "AMD Instinct MI250X",
                "Processes": [
                    {"pid": 5150, "process_name": "/usr/bin/torchrun", "vram_used_bytes": 10737418240, "user": "bob"}
                ],
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            fake_smi = Path(tmp) / "fake_rocm_smi.py"
            fake_smi.write_text(
                f"import json\nprint(json.dumps({rocm_payload!r}))\nprint('---REXP-PS---:0')\nprint('5150 bob')\n",
                encoding="utf-8",
            )

            store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
            ssh_runner = SshRunner()
            host = PluginHost(
                registry=PluginRegistry(inline_overrides={}),
                event_bus=EventBus(),
                store=store,
                ssh_runner=ssh_runner,
            )
            node = store.upsert_node(
                {
                    "id": "node-bw1000",
                    "name": "SCNet BW1000 Node",
                    "provider": "static-ssh",
                    "accelerator": "dcu",
                    "ssh": {"local": True},
                }
            )
            ctx = PluginContext(host, "collectors", "hygon-dcu")
            coll = HygonDcuCollector()
            try:
                cmd = f'"{sys.executable}" "{fake_smi}"'
                gpus, procs = coll.poll_once(node, ctx, command=cmd)
                self.assertEqual(len(gpus), 1)
                self.assertEqual(len(procs), 1)

                snap = store.build_snapshot()
                bw_node = next(n for n in snap["nodes"] if n["id"] == "node-bw1000")
                self.assertEqual(bw_node["channels"]["gpu"]["state"], "connected")
                self.assertEqual(len(bw_node["gpus"]), 1)
                self.assertEqual(bw_node["gpus"][0]["name"], "AMD Instinct MI250X")
                self.assertEqual(bw_node["gpus"][0]["memUsedMiB"], 10240)
                self.assertEqual(bw_node["gpus"][0]["memTotalMiB"], 65536)
                self.assertEqual(bw_node["gpus"][0]["util"], 45)
                self.assertEqual(bw_node["gpus"][0]["processes"][0]["pid"], 5150)
                self.assertEqual(bw_node["gpus"][0]["processes"][0]["user"], "bob")
            finally:
                ssh_runner.stop_all()
                store.close()

    def test_sub_1mib_byte_counts_excluded_before_gpu_filter_and_dash_d_flag(self) -> None:
        # 1. Sub-1 MiB byte-count fields MUST NOT be misinterpreted as MiB!
        small_bytes_payload = {
            "card0": {
                "DCU use (%)": "5",
                "VRAM Total Memory (B)": "68719476736",
                "vram_used": 524288,  # 512 KiB in bytes -> 0 MiB (NOT 524288 MiB!)
                "Unique ID": "0xsmall0",
                "Card series": "BW1000",
                "Processes": [
                    {"pid": 1001, "process_name": "/usr/bin/python3", "VRAM Used": 524288},
                    {"pid": 1002, "process_name": "/usr/bin/worker", "used_memory": "65536"},
                    {"pid": 1003, "process_name": "/usr/bin/trainer", "vram_used": 800000},
                    {"pid": 1004, "process_name": "/usr/bin/explicit_mib", "usedMiB": 4096},
                    {"pid": 1005, "process_name": "/usr/bin/explicit_unit", "vram_used": "2048 MiB"},
                ],
            },
            "card1": {
                "DCU use (%)": "10",
                "memTotalMiB": 65536,
                "memUsedMiB": 512,
                "Unique ID": "0xsmall1",
                "Card series": "BW1000",
            },
        }
        gpus, procs = parse_hygon_smi_json(small_bytes_payload)
        self.assertEqual(gpus[0]["memUsedMiB"], 0)
        self.assertEqual(gpus[1]["memTotalMiB"], 65536)
        self.assertEqual(gpus[1]["memUsedMiB"], 512)
        by_pid = {p["pid"]: p["usedMiB"] for p in procs}
        self.assertEqual(by_pid[1001], 0)
        self.assertEqual(by_pid[1002], 0)
        self.assertEqual(by_pid[1003], 1)
        self.assertEqual(by_pid[1004], 4096)
        self.assertEqual(by_pid[1005], 2048)

        # 2. excludedGpus checked BEFORE gpuFilter regex so faulty excluded DCU stays shielded
        filter_payload = {
            "card0": {
                "Card model": "[N/A]",
                "Unique ID": "0xfault0",
                "VRAM Total Memory (B)": "68719476736",
            },
            "card1": {
                "Card series": "BW1000",
                "Unique ID": "0xbw1",
                "DCU use (%)": "25",
                "VRAM Total Memory (B)": "68719476736",
                "VRAM Total Used Memory (B)": "1073741824",
            },
            "card2": {
                "Card model": "Other Accelerator",
                "Unique ID": "0xother2",
                "DCU use (%)": "0",
                "VRAM Total Memory (B)": "17179869184",
                "VRAM Total Used Memory (B)": "0",
            },
        }
        fgpus, _ = parse_hygon_smi_json(
            filter_payload,
            excluded_gpus=[0],
            excluded_gpu_reasons={"0": "ecc_dead"},
            gpu_filter="BW1000",
        )
        self.assertEqual([g["index"] for g in fgpus], [0, 1])
        self.assertTrue(fgpus[0]["excluded"])
        self.assertEqual(fgpus[0]["excludedReason"], "ecc_dead")
        self.assertEqual(fgpus[1]["name"], "BW1000")

        # 3. build_hygon_smi_command emits space-separated `-d <healthy_idxs>` and poll_once passes it on excluded DCU nodes
        cmd_d = build_hygon_smi_command(device_indices=[1, 2])
        self.assertIn("-d 1 2", cmd_d)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            argv_log = tmp_path / "smi_argv.log"
            fake_ssh_py = tmp_path / "_fake_dcu_ssh.py"
            healthy_payload = {
                "card1": {
                    "DCU use (%)": "33",
                    "VRAM Total Memory (B)": "68719476736",
                    "VRAM Total Used Memory (B)": "4294967296",
                    "Unique ID": "0xbw-card1",
                    "Card series": "BW1000",
                },
                "card2": {
                    "DCU use (%)": "0",
                    "VRAM Total Memory (B)": "68719476736",
                    "VRAM Total Used Memory (B)": "0",
                    "Unique ID": "0xbw-card2",
                    "Card series": "BW1000",
                },
            }
            fake_ssh_py.write_text(
                "import json, pathlib, sys\n"
                f"pathlib.Path({str(argv_log)!r}).write_text(' '.join(sys.argv[1:]), encoding='utf-8')\n"
                f"print(json.dumps({healthy_payload!r}))\n"
                "print('---REXP-PS---:0')\n",
                encoding="utf-8",
            )
            if os.name == "nt":
                ssh_shim = tmp_path / "dcu_ssh.cmd"
                ssh_shim.write_text(f'@echo off\r\n"{sys.executable}" "{fake_ssh_py}" %*\r\n', encoding="utf-8")
            else:
                ssh_shim = tmp_path / "dcu_ssh"
                ssh_shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake_ssh_py}" "$@"\n', encoding="utf-8")
                ssh_shim.chmod(0o755)

            store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
            ssh_runner = SshRunner(binary=str(ssh_shim))
            host = PluginHost(
                registry=PluginRegistry(inline_overrides={}),
                event_bus=EventBus(),
                store=store,
                ssh_runner=ssh_runner,
            )
            node = store.upsert_node(
                {
                    "id": "node-bw-excl",
                    "name": "BW1000 Excluded Node",
                    "provider": "static-ssh",
                    "accelerator": "dcu",
                    "excludedGpus": [0],
                    "excludedGpuReasons": {"0": "hardware_fault"},
                    "physicalToSlurmIndex": {"1": 0, "2": 1},
                    "ssh": {"host": "198.51.100.66", "user": "tester"},
                }
            )
            ctx = PluginContext(host, "collectors", "hygon-dcu")
            coll = HygonDcuCollector()
            try:
                polled_gpus, _ = coll.poll_once(node, ctx)
                self.assertTrue(argv_log.is_file())
                invoked_cmd = argv_log.read_text(encoding="utf-8")
                self.assertIn("-d 1 2", invoked_cmd)
                self.assertEqual([g["index"] for g in polled_gpus], [0, 1, 2])
                self.assertTrue(polled_gpus[0]["excluded"])
                self.assertEqual(polled_gpus[0]["excludedReason"], "hardware_fault")
                self.assertEqual(polled_gpus[1]["memUsedMiB"], 4096)

                # All-excluded DCU node runs only SSH liveness (`true`), NEVER hy-smi, and emits shielded card 0
                argv_log.unlink()
                all_excl_node = store.upsert_node(
                    {
                        "id": "node-bw-all-excl",
                        "name": "BW1000 All Excluded",
                        "provider": "static-ssh",
                        "accelerator": "dcu",
                        "excludedGpus": [0],
                        "excludedGpuReasons": {"0": "dead_dcu"},
                        "meta": {"gpuCount": 1},
                        "ssh": {"host": "198.51.100.67", "user": "tester"},
                    }
                )
                all_gpus, _ = coll.poll_once(all_excl_node, ctx)
                if argv_log.exists():
                    self.assertNotIn("hy-smi", argv_log.read_text(encoding="utf-8"))
                self.assertEqual(len(all_gpus), 1)
                self.assertTrue(all_gpus[0]["excluded"])
                self.assertEqual(all_gpus[0]["excludedReason"], "dead_dcu")
            finally:
                ssh_runner.stop_all()
                store.close()


# ---------------------------------------------------------------------------
# Suite 3: SCNet HPC/Slurm & `efile` Real Local HTTP Server Tests
# ---------------------------------------------------------------------------


class TestSCNetHpcSlurmAndEfileRealHttp(unittest.TestCase):
    def test_scnet_hpc_slurm_bw1000_ppn_guard_and_efile_operations(self) -> None:
        valid_jwt = _make_jwt(int(time.time() * 1000) + 3_600_000)
        recorded: dict = {
            "submit_bodies": [],
            "cancel_queries": [],
            "mkdir_calls": [],
            "queue_paths": [],
        }

        def _handler(method: str, path: str, query: dict, headers: dict, body: dict | None):
            low_h = {k.lower(): v for k, v in headers.items()}
            if path == "/api/user/v3/tokens":
                expected = sign_scnet_request("AK-HPC", "SK-HPC", "scnet-alice", low_h["timestamp"])
                if low_h.get("signature") != expected:
                    return 401, {"code": "401", "msg": "bad signature"}
                return 200, {"code": "0", "data": [{"clusterId": "101", "clusterName": "cn-bw", "token": valid_jwt}]}

            if low_h.get("token") != valid_jwt:
                return 401, {"code": "401", "msg": "missing or invalid token"}

            if path == "/ac/openapi/v2/center":
                return 200, {
                    "code": "0",
                    "data": {
                        "name": "bw-center",
                        "aiUrls": [{"enable": True, "url": srv.base_url}],
                        "hpcUrls": [{"enable": True, "url": srv.base_url}],
                        "efileUrls": [{"enable": True, "url": srv.base_url}],
                        "clusterUserInfo": {"clusterUserName": "hpc_alice"},
                    },
                }

            if path == "/hpc/openapi/v2/cluster" and method == "GET":
                return 200, {
                    "code": "0",
                    "data": [
                        {"id": "167890", "text": "BW1000-Cluster", "jobManagerType": "SLURM"},
                    ],
                }

            if path.startswith("/hpc/openapi/v2/queuenames/users/") and method == "GET":
                recorded["queue_paths"].append((path, query))
                return 200, {
                    "code": "0",
                    "data": [
                        {
                            "queName": "kshdnormal",
                            "queFreeNodes": 12,
                            "queNodes": 64,
                            "queMaxNcpus": 64,
                            "queMaxDcu": 4,
                            "queMaxWallTime": "72:00:00",
                        },
                        {"queName": "cpu_debug", "queFreeNodes": 8, "queNodes": 16},
                    ],
                }

            if path == "/hpc/openapi/v2/jobs" and method == "GET":
                return 200, {
                    "code": "0",
                    "data": {
                        "total": 2,
                        "list": [
                            {
                                "jobId": "900101",
                                "jobName": "bw1000-eval",
                                "queue": "kshdnormal",
                                "jobStatus": "RUNNING",
                                "user": "hpc_alice",
                                "nodeNum": 1,
                                "procNum": 15,
                                "dcuNum": 1,
                                "workDir": "/work/home/hpc_alice/exp1",
                            },
                            {
                                "jobId": "900102",
                                "jobName": "bw1000-train",
                                "queue": "kshdnormal",
                                "jobStatus": "PENDING",
                                "user": "hpc_alice",
                                "nodeNum": 1,
                                "procNum": 32,
                                "dcuNum": 4,
                            },
                        ],
                    },
                }

            if path == "/hpc/openapi/v2/apptemplates/BASIC/BASE/job" and method == "POST":
                recorded["submit_bodies"].append(body)
                return 200, {"code": "0", "data": {"jobId": f"900{200 + len(recorded['submit_bodies'])}"}}

            if path == "/hpc/openapi/v2/jobs" and method == "DELETE":
                recorded["cancel_queries"].append(body if isinstance(body, dict) else query)
                return 200, {"code": "0", "data": {"cancelled": (body or query).get("strJobInfoMap")}}

            if path == "/efile/openapi/v2/file/list" and method == "GET":
                return 200, {
                    "code": "0",
                    "data": {
                        "total": 2,
                        "fileList": [
                            {"name": "checkpoints", "isDirectory": True, "size": 4096, "owner": "hpc_alice"},
                            {"name": "train.py", "isDirectory": False, "size": 2048, "owner": "hpc_alice"},
                        ],
                    },
                }

            if path == "/efile/openapi/v2/file/mkdir" and method == "POST":
                recorded["mkdir_calls"].append((query, body))
                return 200, {"code": "0", "data": {"created": True}}

            return 404, {"code": "404", "msg": f"unhandled {method} {path}"}

        srv = _RealLocalHttpServer(_handler)
        try:
            prov = SCNetProvider(
                user="scnet-alice",
                access_key="AK-HPC",
                secret_key="SK-HPC",
                api_base=srv.base_url,
                www_base=srv.base_url,
            )

            # 1. Clusters
            cl = prov.list_hpc_clusters("101")
            self.assertTrue(cl["configured"])
            self.assertEqual(cl["clusters"][0]["jobManagerId"], "167890")
            self.assertEqual(cl["clusters"][0]["name"], "BW1000-Cluster")

            # 2. Queues (verifies clusterUserName from /center is used in path)
            qs = prov.list_hpc_queues("101", "167890")
            self.assertEqual([q["name"] for q in qs["queues"]], ["kshdnormal", "cpu_debug"])
            self.assertEqual(qs["username"], "hpc_alice")
            self.assertEqual(recorded["queue_paths"][0][0], "/hpc/openapi/v2/queuenames/users/hpc_alice")
            self.assertEqual(recorded["queue_paths"][0][1]["strJobManagerID"], "167890")

            # 3. List HPC jobs (including limit)
            jobs = prov.list_hpc_jobs("101", "167890", limit=1)
            self.assertEqual(jobs["total"], 2)
            self.assertEqual(len(jobs["jobs"]), 1)
            self.assertEqual(jobs["jobs"][0]["jobId"], "900101")
            self.assertEqual(jobs["jobs"][0]["ppn"], 15)

            # 4. BW1000 ppn >= 15 default guard
            # 4a. Omitting ppn on BW1000 queue defaults to 15 (NOT 4!)
            sub_default = prov.submit_hpc_job(
                "101",
                "167890",
                queue="kshdnormal",
                cmd="bash /work/home/hpc_alice/exp1/run.sh",
                work_dir="/work/home/hpc_alice/exp1",
                job_name="bw-default",
            )
            self.assertTrue(sub_default["ok"])
            self.assertEqual(sub_default["ppn"], BW1000_MIN_PPN)
            self.assertTrue(sub_default["ppnGuardApplied"])
            self.assertFalse(sub_default["ppnGuardOverridden"])
            self.assertEqual(recorded["submit_bodies"][0]["mapAppJobInfo"]["GAP_PPN"], "15")

            # 4b. Explicitly passing ppn=4 on BW1000 WITHOUT allow_low_ppn=True MUST fail locally (no HTTP sent)
            with self.assertRaises(ValueError) as low_err:
                prov.submit_hpc_job(
                    "101",
                    "167890",
                    queue="kshdnormal",
                    cmd="bash run.sh",
                    work_dir="/work/home/hpc_alice/exp1",
                    ppn=4,
                )
            self.assertIn("ppn >= 15", str(low_err.exception))
            self.assertEqual(len(recorded["submit_bodies"]), 1)

            # 4c. Smuggling GAP_PPN="4" via extra_job_info is also blocked
            with self.assertRaises(ValueError):
                prov.submit_hpc_job(
                    "101",
                    "167890",
                    queue="kshdnormal",
                    cmd="bash run.sh",
                    work_dir="/work/home/hpc_alice/exp1",
                    extra_job_info={"GAP_PPN": "4"},
                )
            self.assertEqual(len(recorded["submit_bodies"]), 1)

            # 4d. Explicit override `allow_low_ppn=True` succeeds and marks ppnGuardOverridden=True
            sub_override = prov.submit_hpc_job(
                "101",
                "167890",
                queue="kshdnormal",
                cmd="bash run.sh",
                work_dir="/work/home/hpc_alice/exp1",
                ppn=4,
                allow_low_ppn=True,
            )
            self.assertEqual(sub_override["ppn"], 4)
            self.assertTrue(sub_override["ppnGuardOverridden"])
            self.assertEqual(recorded["submit_bodies"][1]["mapAppJobInfo"]["GAP_PPN"], "4")

            # 4e. Pure CPU job (dcu=0, accelerator_type="cpu") allows ppn=4 without override
            sub_cpu = prov.submit_hpc_job(
                "101",
                "167890",
                queue="cpu_debug",
                cmd="bash cpu_check.sh",
                work_dir="/work/home/hpc_alice/exp1",
                dcu=0,
                ppn=4,
                accelerator_type="cpu",
            )
            self.assertEqual(sub_cpu["ppn"], 4)
            self.assertFalse(sub_cpu["ppnGuardApplied"])
            self.assertNotIn("GAP_NDCU", recorded["submit_bodies"][2]["mapAppJobInfo"])
            self.assertNotIn("GAP_DCU", recorded["submit_bodies"][2]["mapAppJobInfo"])
            self.assertEqual(recorded["submit_bodies"][0]["mapAppJobInfo"]["GAP_NDCU"], "1")
            self.assertEqual(recorded["submit_bodies"][0]["mapAppJobInfo"]["GAP_SUBMIT_TYPE"], "cmd")
            self.assertEqual(recorded["submit_bodies"][0]["mapAppJobInfo"]["GAP_NPROC"], "15")

            # 5. Cancel HPC job (real SCNet OpenAPI form-urlencoded DELETE /jobs)
            canceled = prov.cancel_hpc_job("101", "167890", sub_default["jobId"])
            self.assertTrue(canceled["ok"])
            self.assertEqual(recorded["cancel_queries"][0]["jobMethod"], "5")
            self.assertEqual(
                recorded["cancel_queries"][0]["strJobInfoMap"],
                f"167890,hpc_alice:{sub_default['jobId']}:",
            )

            # 6. efile_ls & efile_mkdir + path traversal guard
            ls_res = prov.efile_ls("101", "/work/home/hpc_alice/exp1")
            self.assertTrue(ls_res["configured"])
            self.assertEqual(ls_res["total"], 2)
            self.assertEqual(ls_res["entries"][0]["name"], "checkpoints")
            self.assertTrue(ls_res["entries"][0]["isDir"])
            self.assertEqual(ls_res["entries"][1]["name"], "train.py")
            self.assertFalse(ls_res["entries"][1]["isDir"])

            mk_res = prov.efile_mkdir("101", "/work/home/hpc_alice/exp1/out")
            self.assertTrue(mk_res["ok"])
            self.assertEqual(recorded["mkdir_calls"][0][0]["path"], "/work/home/hpc_alice/exp1/out")
            self.assertEqual(recorded["mkdir_calls"][0][1]["createParents"], True)

            with self.assertRaises(ValueError):
                prov.efile_ls("101", "/work/../etc/passwd")
            with self.assertRaises(ValueError):
                prov.efile_mkdir("101", "relative/path")

            # 7. Graceful unconfigured fallback
            unconf = SCNetProvider(user="", access_key="", secret_key="", api_base=srv.base_url, www_base=srv.base_url)
            self.assertFalse(unconf.list_hpc_clusters("101")["configured"])
            self.assertFalse(unconf.list_hpc_queues("101", "167890")["configured"])
            self.assertFalse(unconf.list_hpc_jobs("101", "167890")["configured"])
            self.assertFalse(unconf.efile_ls("101", "/work")["configured"])
            self.assertFalse(unconf.efile_mkdir("101", "/work/new")["configured"])
        finally:
            srv.close()


# ---------------------------------------------------------------------------
# Suite 4: P1 & P2 Security / Invariant Regression Tests (Helium XHigh Review)
# ---------------------------------------------------------------------------


class TestIterationBReviewRegressions(unittest.TestCase):
    def test_p1_strict_one_session_per_account_invariant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cli_path = _write_fake_colab_cli(tmp_path)
            cfg_a = tmp_path / "acct-strict"
            _write_oauth_token(cfg_a, ccu_balance=80.0, burn_rate=1.5)

            prov = ColabProvider(
                binary=str(cli_path),
                default_account="strict",
                accounts={"strict": {"configDir": str(cfg_a), "maxConcurrency": 1}},
            )
            sched = ColabScheduler(prov, db_path=":memory:", default_idle_timeout_s=60.0, reap_interval_s=5.0)
            store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
            host = PluginHost(
                registry=PluginRegistry(inline_overrides={}),
                event_bus=EventBus(),
                store=store,
                ssh_runner=SshRunner(),
            )
            host.register_provider(prov, enabled=True)
            router = Router()
            ColabModulePlugin(provider=prov, scheduler=sched).register_routes(
                router,
                PluginContext(host, "modules", "colab"),
            )
            try:
                # 1. Creating a 2nd session via REST or provider while 1 live session exists -> 409 CONCURRENCY_LIMIT_EXCEEDED
                _, s1 = router.dispatch(
                    "POST",
                    "/api/plugins/colab/sessions",
                    body={"name": "s1", "gpu": "T4", "account": "strict"},
                    user=_admin_user(),
                )
                self.assertEqual(s1["name"], "s1")

                with self.assertRaises(RouteError) as dup_ctx:
                    router.dispatch(
                        "POST",
                        "/api/plugins/colab/sessions",
                        body={"name": "s2", "gpu": "T4", "account": "strict"},
                        user=_admin_user(),
                    )
                self.assertEqual(dup_ctx.exception.status, 409)
                self.assertEqual(dup_ctx.exception.code, "CONCURRENCY_LIMIT_EXCEEDED")

                with self.assertRaises(ColabConcurrencyError):
                    prov.create_session("s3", gpu="T4", account="strict")

                # Ephemeral job cannot bypass active manual session
                _, blocked_eph = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={"mode": "ephemeral", "command": "print('blocked')", "account": "strict"},
                    user=_admin_user(),
                )
                blocked_done = sched.wait_for_job(blocked_eph["job"]["jobId"], timeout_s=10.0)
                self.assertEqual(blocked_done["status"], "failed")
                self.assertIn("active live session", str(blocked_done["error"]))

                # Stop manual session s1
                router.dispatch(
                    "POST",
                    "/api/plugins/colab/sessions/s1/stop",
                    body={"account": "strict", "confirm": True},
                    user=_admin_user(),
                )

                # 2. Active running ephemeral job blocks POST /api/plugins/colab/sessions with 409
                _, slow_eph = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={
                        "mode": "ephemeral",
                        "command": "print('running')",
                        "args": ["--sleep", "0.45"],
                        "account": "strict",
                    },
                    user=_admin_user(),
                )
                with self.assertRaises(RouteError) as sess_while_job:
                    router.dispatch(
                        "POST",
                        "/api/plugins/colab/sessions",
                        body={"name": "during-job", "gpu": "T4", "account": "strict"},
                        user=_admin_user(),
                    )
                self.assertEqual(sess_while_job.exception.status, 409)
                self.assertEqual(sess_while_job.exception.code, "CONCURRENCY_LIMIT_EXCEEDED")
                self.assertEqual(sched.wait_for_job(slow_eph["job"]["jobId"], timeout_s=10.0)["status"], "completed")

                # 3. Pooled job on T4 -> mismatched pooled job on L4 MUST stop T4 session FIRST
                _, p_t4 = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={"mode": "pooled", "gpu": "T4", "command": "echo on-t4", "account": "strict"},
                    user=_admin_user(),
                )
                t4_done = sched.wait_for_job(p_t4["job"]["jobId"], timeout_s=10.0)
                self.assertEqual(t4_done["status"], "completed")
                t4_sess = t4_done["sessionName"]
                self.assertEqual(len(prov.list_active_sessions_for_account("strict")), 1)

                _, p_l4 = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={"mode": "pooled", "gpu": "L4", "command": "echo on-l4", "account": "strict"},
                    user=_admin_user(),
                )
                l4_done = sched.wait_for_job(p_l4["job"]["jobId"], timeout_s=10.0)
                self.assertEqual(l4_done["status"], "completed")
                l4_sess = l4_done["sessionName"]
                self.assertNotEqual(l4_sess, t4_sess)
                live_after_l4 = prov.list_active_sessions_for_account("strict")
                self.assertEqual([s["name"] for s in live_after_l4], [l4_sess])

                # 4. Ephemeral job while L4 pooled session is idle MUST stop L4 pooled session FIRST
                _, eph_after_pool = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={"mode": "ephemeral", "gpu": "T4", "command": "print('after-pool')", "account": "strict"},
                    user=_admin_user(),
                )
                self.assertEqual(sched.wait_for_job(eph_after_pool["job"]["jobId"], timeout_s=10.0)["status"], "completed")
                self.assertEqual(prov.list_active_sessions_for_account("strict"), [])

                # Verify CLI invocation ordering: stop(t4) < new(l4) and stop(l4) < run(after-pool)
                invs = _read_invocations(cfg_a)
                idx_stop_t4 = next(i for i, r in enumerate(invs) if r["sub"] == "stop" and t4_sess in r["argv"])
                idx_new_l4 = next(i for i, r in enumerate(invs) if r["sub"] == "new" and l4_sess in r["argv"])
                idx_stop_l4 = next(i for i, r in enumerate(invs) if r["sub"] == "stop" and l4_sess in r["argv"])
                idx_run_after = max(i for i, r in enumerate(invs) if r["sub"] == "run")
                self.assertLess(idx_stop_t4, idx_new_l4)
                self.assertLess(idx_stop_l4, idx_run_after)
            finally:
                sched.close()
                store.close()

    def test_p1_scnet_bw1000_ppn_and_extra_job_info_bypass_guards(self) -> None:
        # _is_bw1000_target checks dcu > 0, GAP_DCU, and queue tokens BEFORE accelerator_type="cpu"
        self.assertTrue(_is_bw1000_target("normal", "cpu", 1))
        self.assertTrue(_is_bw1000_target("kshdnormal", "cpu", 0))
        self.assertTrue(_is_bw1000_target("normal", "cpu", 0, extra_job_info={"gap_dcu": "1"}))
        self.assertFalse(_is_bw1000_target("cpu_debug", "cpu", 0))

        prov = SCNetProvider(
            user="u",
            access_key="ak",
            secret_key="sk",
            api_base="http://127.0.0.1:1",
            www_base="http://127.0.0.1:1",
        )
        # Bypass attempt 1: accelerator_type="cpu" with dcu=1 and ppn=4
        with self.assertRaises(ValueError):
            prov.submit_hpc_job(
                "101",
                "jm-1",
                queue="normal",
                cmd="bash run.sh",
                work_dir="/work/u",
                dcu=1,
                ppn=4,
                accelerator_type="cpu",
            )
        # Bypass attempt 2: accelerator_type="cpu" on BW1000 queue (`kshdnormal`) with dcu=0 and ppn=4
        with self.assertRaises(ValueError):
            prov.submit_hpc_job(
                "101",
                "jm-1",
                queue="kshdnormal",
                cmd="bash run.sh",
                work_dir="/work/u",
                dcu=0,
                ppn=4,
                accelerator_type="cpu",
            )
        # Bypass attempt 3: case-insensitive protected GAP_* keys in extra_job_info
        for bad_extra in (
            {"gap_ppn": "4"},
            {"Gap_Ppn": "15"},
            {"gap_dcu": "1"},
            {"GAP_DCU": "4"},
            {"gap_queue": "kshdnormal"},
            {"GAP_QUEUE": "bw1000"},
            {"gap_nnode": "4"},
            {"GAP_NNODE": "2"},
            {"gap_work_dir": "/work/../etc"},
            {"GAP_STD_OUT_FILE": "relative.out"},
            {"gap_std_err_file": "/tmp/../etc/err"},
            {"Gap_Env_File": "/tmp/../etc/env"},
        ):
            with self.assertRaises(ValueError, msg=f"Should reject extra_job_info={bad_extra!r}"):
                prov.submit_hpc_job(
                    "101",
                    "jm-1",
                    queue="cpu_debug",
                    cmd="bash run.sh",
                    work_dir="/work/u",
                    dcu=0,
                    ppn=4,
                    accelerator_type="cpu",
                    extra_job_info=bad_extra,
                )

    def test_p1_colab_script_path_confinement_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cli_path = _write_fake_colab_cli(tmp_path)
            cfg_a = tmp_path / "acct-sec"
            _write_oauth_token(cfg_a, ccu_balance=80.0, burn_rate=1.0)
            allowed_dir = tmp_path / "allowed_scripts"
            allowed_dir.mkdir()
            outside_script = tmp_path / "outside_secret.py"
            outside_script.write_text("print('outside')\n", encoding="utf-8")
            inside_script = allowed_dir / "safe_train.py"
            inside_script.write_text("print('inside-ok')\n", encoding="utf-8")

            prov = ColabProvider(
                binary=str(cli_path),
                default_account="sec",
                accounts={"sec": {"configDir": str(cfg_a), "maxConcurrency": 1}},
            )

            # 1. No allowedScriptRoots configured -> any script path fails with 403 FORBIDDEN_SCRIPT_PATH
            sched_locked = ColabScheduler(prov, db_path=":memory:", auto_start=False)
            store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
            host = PluginHost(
                registry=PluginRegistry(inline_overrides={}),
                event_bus=EventBus(),
                store=store,
                ssh_runner=SshRunner(),
            )
            host.register_provider(prov, enabled=True)
            router_locked = Router()
            ColabModulePlugin(provider=prov, scheduler=sched_locked).register_routes(
                router_locked,
                PluginContext(host, "modules", "colab"),
            )
            try:
                with self.assertRaises(RouteError) as no_root_err:
                    router_locked.dispatch(
                        "POST",
                        "/api/plugins/colab/jobs/submit",
                        body={"mode": "ephemeral", "script": str(inside_script), "account": "sec"},
                        user=_admin_user(),
                    )
                self.assertEqual(no_root_err.exception.status, 403)
                self.assertEqual(no_root_err.exception.code, "FORBIDDEN_SCRIPT_PATH")
            finally:
                sched_locked.close()

            # 2. With allowedScriptRoots=[allowed_dir] -> outside & traversal return 403, inside succeeds
            sched_scoped = ColabScheduler(
                prov,
                db_path=":memory:",
                allowed_script_roots=[allowed_dir],
                auto_start=False,
            )
            router_scoped = Router()
            ColabModulePlugin(provider=prov, scheduler=sched_scoped).register_routes(
                router_scoped,
                PluginContext(host, "modules", "colab"),
            )
            try:
                for forbidden in (
                    str(outside_script),
                    str(allowed_dir / ".." / "outside_secret.py"),
                    str(tmp_path / "does_not_exist_outside.py"),
                ):
                    with self.assertRaises(RouteError) as forb_err:
                        router_scoped.dispatch(
                            "POST",
                            "/api/plugins/colab/jobs/submit",
                            body={"mode": "ephemeral", "script": forbidden, "account": "sec"},
                            user=_admin_user(),
                        )
                    self.assertEqual(forb_err.exception.status, 403)
                    self.assertEqual(forb_err.exception.code, "FORBIDDEN_SCRIPT_PATH")

                with self.assertRaises(ColabForbiddenPathError):
                    sched_scoped.submit_job(mode="ephemeral", script=str(outside_script), account="sec")

                _, ok_sub = router_scoped.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={"mode": "ephemeral", "script": str(inside_script), "account": "sec"},
                    user=_admin_user(),
                )
                done = sched_scoped.wait_for_job(ok_sub["job"]["jobId"], timeout_s=10.0)
                self.assertEqual(done["status"], "completed")
            finally:
                sched_scoped.close()
                store.close()

    def test_p1_plugin_host_stops_module_on_stop_all_and_set_enabled_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cli_path = _write_fake_colab_cli(tmp_path)
            cfg_a = tmp_path / "acct-life"
            _write_oauth_token(cfg_a, ccu_balance=80.0, burn_rate=1.0)

            prov = ColabProvider(
                binary=str(cli_path),
                default_account="life",
                accounts={"life": {"configDir": str(cfg_a), "maxConcurrency": 1}},
            )

            # Case A: host.set_enabled("modules", "colab", False) invokes module.stop()
            store1 = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
            host1 = PluginHost(
                registry=PluginRegistry(inline_overrides={}),
                event_bus=EventBus(),
                store=store1,
                ssh_runner=SshRunner(),
            )
            mod1 = ColabModulePlugin(provider=prov, db_path=tmp_path / "life1.db")
            host1.register_provider(prov, enabled=True)
            host1.register_module(mod1, enabled=True)
            router1 = Router()
            host1.mount_module_routes(router1)
            try:
                _, sub1 = router1.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={
                        "mode": "ephemeral",
                        "command": "print('slow')",
                        "args": ["--sleep", "10.0"],
                        "account": "life",
                    },
                    user=_admin_user(),
                )
                sched1 = mod1._scheduler
                assert sched1 is not None
                reaper1 = sched1._reaper_thread
                assert reaper1 is not None and reaper1.is_alive()

                host1.set_enabled("modules", "colab", False)
                self.assertTrue(sched1._closed)
                self.assertFalse(reaper1.is_alive())
                self.assertFalse(host1.is_module_enabled("colab"))
                self.assertIsNone(mod1._scheduler)
            finally:
                host1.stop_all()
                store1.close()

            # Case B: host.stop_all() invokes module.stop() cleanly
            store2 = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
            host2 = PluginHost(
                registry=PluginRegistry(inline_overrides={}),
                event_bus=EventBus(),
                store=store2,
                ssh_runner=SshRunner(),
            )
            mod2 = ColabModulePlugin(provider=prov, db_path=tmp_path / "life2.db")
            host2.register_provider(prov, enabled=True)
            host2.register_module(mod2, enabled=True)
            router2 = Router()
            host2.mount_module_routes(router2)
            try:
                router2.dispatch("GET", "/api/plugins/colab/status", user=_admin_user())
                sched2 = mod2._scheduler
                assert sched2 is not None
                reaper2 = sched2._reaper_thread
                assert reaper2 is not None and reaper2.is_alive()

                host2.stop_all()
                self.assertTrue(sched2._closed)
                self.assertFalse(reaper2.is_alive())
            finally:
                store2.close()

    def test_p1_max_burn_rate_cannot_loosen_server_guard_and_p2_fixes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cli_path = _write_fake_colab_cli(tmp_path)
            cfg_a = tmp_path / "acct-burn"
            _write_oauth_token(cfg_a, ccu_balance=80.0, burn_rate=2.0)

            prov_tight = ColabProvider(
                binary=str(cli_path),
                default_account="burn",
                max_burn_rate=1.5,
                accounts={"burn": {"configDir": str(cfg_a), "maxConcurrency": 1}},
            )
            sched_tight = ColabScheduler(prov_tight, db_path=":memory:", max_burn_rate=1.5, auto_start=False)
            store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
            host = PluginHost(
                registry=PluginRegistry(inline_overrides={}),
                event_bus=EventBus(),
                store=store,
                ssh_runner=SshRunner(),
            )
            host.register_provider(prov_tight, enabled=True)
            router = Router()
            ColabModulePlugin(provider=prov_tight, scheduler=sched_tight).register_routes(
                router,
                PluginContext(host, "modules", "colab"),
            )
            try:
                # Caller trying to loosen maxBurnRate=100.0 cannot override server 1.5/h limit
                with self.assertRaises(RouteError) as sess_burn_err:
                    router.dispatch(
                        "POST",
                        "/api/plugins/colab/sessions",
                        body={"name": "burn-s1", "gpu": "T4", "account": "burn", "maxBurnRate": 100.0},
                        user=_admin_user(),
                    )
                self.assertEqual(sess_burn_err.exception.status, 409)
                self.assertEqual(sess_burn_err.exception.code, "CCU_GUARD_REJECTED")

                with self.assertRaises(RouteError) as job_burn_err:
                    router.dispatch(
                        "POST",
                        "/api/plugins/colab/jobs/submit",
                        body={"mode": "ephemeral", "command": "print(1)", "account": "burn", "maxBurnRate": 100.0},
                        user=_admin_user(),
                    )
                self.assertEqual(job_burn_err.exception.status, 409)
                self.assertEqual(job_burn_err.exception.code, "CCU_GUARD_REJECTED")

                # Non-finite / non-positive maxBurnRate values rejected with 400
                for bad_rate in (0, -1.5, float("nan"), float("inf"), True):
                    with self.assertRaises(RouteError) as bad_err:
                        router.dispatch(
                            "POST",
                            "/api/plugins/colab/jobs/submit",
                            body={"mode": "ephemeral", "command": "print(1)", "account": "burn", "maxBurnRate": bad_rate},
                            user=_admin_user(),
                        )
                    self.assertEqual(bad_err.exception.status, 400)
            finally:
                sched_tight.close()

            # Per-job maxBurnRate tightening & SQLite persistence
            prov_loose = ColabProvider(
                binary=str(cli_path),
                default_account="burn",
                max_burn_rate=5.0,
                accounts={"burn": {"configDir": str(cfg_a), "maxConcurrency": 1}},
            )
            sched_loose = ColabScheduler(prov_loose, db_path=tmp_path / "burn.db", max_burn_rate=5.0, auto_start=False)
            try:
                # Tighter caller limit (1.5 < burn_rate 2.0) blocks submission
                with self.assertRaises(ColabGuardError):
                    sched_loose.submit_job(mode="ephemeral", command="print(1)", account="burn", max_burn_rate=1.5)

                # Valid tighter caller limit (3.0 < server 5.0, >= burn_rate 2.0) persists as 3.0
                j = sched_loose.submit_job(mode="ephemeral", command="print('ok')", account="burn", max_burn_rate=3.0)
                done = sched_loose.wait_for_job(j["jobId"], timeout_s=10.0)
                self.assertEqual(done["status"], "completed")
                self.assertEqual(done["maxBurnRate"], 3.0)
            finally:
                sched_loose.close()
                store.close()

            # P2 #1: --mock mode disables `colab` provider
            kernel = create_hub_kernel(mock_mode=True, sqlite_path=":memory:", discover_entry_points=False)
            try:
                self.assertFalse(kernel.registry.is_enabled("providers", "colab"))
                self.assertFalse(kernel.plugin_host.providers["colab"]["enabled"])
            finally:
                kernel.stop()

            # P2 #2: build_run_argv inserts `--` before script_path
            argv, _ = prov_loose.build_run_argv("-weird-name.py", args=["--flag"], gpu="T4", account="burn")
            dash_idx = argv.index("--")
            self.assertEqual(argv[dash_idx + 1], "-weird-name.py")
            self.assertEqual(argv[dash_idx + 2], "--flag")

            # P2 #3: validate_proxy_url redacts credentials in error messages
            for bad_proxy in (
                "ftp://alice:supersecret@proxy.example.local:8080",
                "http://alice:supersecret@proxy.example.local:8080\ninjected",
            ):
                with self.assertRaises(ValueError) as perr:
                    validate_proxy_url(bad_proxy)
                self.assertNotIn("supersecret", str(perr.exception))
                self.assertNotIn("alice", str(perr.exception))

            # P2 #4: hygon_dcu.py preserves `usedMiB` unit on per-card & system PID dict entries
            hy_payload = {
                "card0": {
                    "DCU use (%)": "50",
                    "VRAM Total Memory (B)": "68719476736",
                    "VRAM Total Used Memory (B)": "6442450944",
                    "Unique ID": "0xcard0",
                    "PID101": {"name": "worker_a", "usedMiB": 4096},
                },
                "system": {
                    "PID202": {"name": "worker_b", "GPU(s)": "0", "usedMiB": 2048},
                },
            }
            _, hy_procs = parse_hygon_smi_json(hy_payload)
            by_pid = {p["pid"]: p["usedMiB"] for p in hy_procs}
            self.assertEqual(by_pid[101], 4096)
            self.assertEqual(by_pid[202], 2048)

    def test_p1_colab_audit_events_stopping_recovery_stop_failure_retry_and_stop_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cli_path = _write_fake_colab_cli(tmp_path)
            cfg_a = tmp_path / "acct-audit"
            _write_oauth_token(cfg_a, ccu_balance=80.0, burn_rate=1.0)
            db_file = tmp_path / "audit_colab.db"

            prov = ColabProvider(
                binary=str(cli_path),
                default_account="audit",
                accounts={"audit": {"configDir": str(cfg_a), "maxConcurrency": 1}},
            )
            sched = ColabScheduler(prov, db_path=db_file, default_idle_timeout_s=0.05, auto_start=False)
            store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
            host = PluginHost(
                registry=PluginRegistry(inline_overrides={}),
                event_bus=EventBus(),
                store=store,
                ssh_runner=SshRunner(),
            )
            host.register_provider(prov, enabled=True)
            router = Router()
            ColabModulePlugin(provider=prov, scheduler=sched).register_routes(
                router,
                PluginContext(host, "modules", "colab"),
            )
            bob = _writer_user("writer-bob")
            carol = _writer_user("writer-carol")
            try:
                # 1. P1 #6: POST /sessions/:name/stop requires confirm=True, owner/admin, and non-busy
                _, bob_sess = router.dispatch(
                    "POST",
                    "/api/plugins/colab/sessions",
                    body={"name": "bob-s1", "gpu": "T4", "account": "audit", "pooled": True},
                    user=bob,
                )
                self.assertEqual(bob_sess["name"], "bob-s1")

                # P1 #3: _record_event actually persisted event into TelemetryStore using `meta=`
                evts = [e for e in store.recent_events(limit=20) if e.get("source") == "module:colab"]
                self.assertGreaterEqual(len(evts), 1)
                self.assertEqual(evts[0]["meta"]["session"], "bob-s1")

                # Missing or non-strict confirm -> 400 CONFIRMATION_REQUIRED
                for bad_body in ({}, {"confirm": False}, {"confirm": "true"}, {"confirm": 1}):
                    with self.assertRaises(RouteError) as cm_conf:
                        router.dispatch(
                            "POST",
                            "/api/plugins/colab/sessions/bob-s1/stop",
                            body={**bad_body, "account": "audit"},
                            user=bob,
                        )
                    self.assertEqual(cm_conf.exception.status, 400)
                    self.assertEqual(cm_conf.exception.code, "CONFIRMATION_REQUIRED")

                # Different non-admin writer cannot stop bob's session -> 403 FORBIDDEN
                with self.assertRaises(RouteError) as cm_forb:
                    router.dispatch(
                        "POST",
                        "/api/plugins/colab/sessions/bob-s1/stop",
                        body={"confirm": True, "account": "audit"},
                        user=carol,
                    )
                self.assertEqual(cm_forb.exception.status, 403)
                self.assertEqual(cm_forb.exception.code, "FORBIDDEN")

                # Busy pooled session cannot be stopped even by admin -> 409 SESSION_BUSY
                _, busy_job = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={
                        "mode": "pooled",
                        "sessionName": "bob-s1",
                        "command": "sleep 5.0",
                        "account": "audit",
                    },
                    user=bob,
                )
                busy_job_id = busy_job["job"]["jobId"]
                # Wait until pooled session transitions to busy
                wait_deadline = time.monotonic() + 5.0
                while time.monotonic() < wait_deadline:
                    if sched.get_session_state("bob-s1")["busy"]:
                        break
                    time.sleep(0.02)
                self.assertTrue(sched.get_session_state("bob-s1")["busy"])

                with self.assertRaises(RouteError) as cm_busy:
                    router.dispatch(
                        "POST",
                        "/api/plugins/colab/sessions/bob-s1/stop",
                        body={"confirm": True, "account": "audit"},
                        user=_admin_user(),
                    )
                self.assertEqual(cm_busy.exception.status, 409)
                self.assertEqual(cm_busy.exception.code, "SESSION_BUSY")

                # 2. P1 #5: Failed stop_session during cancel_job(stopSession=True) restores state to `ready`
                fail_flag = cfg_a / "fail_stop"
                fail_flag.write_text("1", encoding="utf-8")
                _, cancel_res = router.dispatch(
                    "POST",
                    f"/api/plugins/colab/jobs/{busy_job_id}/cancel",
                    body={"confirm": True, "stopSession": True},
                    user=bob,
                )
                self.assertEqual(cancel_res["job"]["status"], "cancelled")
                self.assertFalse(cancel_res.get("sessionStopped"))
                self.assertTrue(cancel_res.get("sessionStopError"))
                self.assertEqual(sched.get_session_state("bob-s1")["status"], "ready")

                # P1 #5: Failed stop_session during reap_idle_sessions restores state to `ready` (not `stopped`)
                future_ms = int(time.time() * 1000) + 60_000
                reaped_fail = sched.reap_idle_sessions(now_ms=future_ms)
                self.assertEqual(reaped_fail, [])
                self.assertEqual(sched.get_session_state("bob-s1")["status"], "ready")

                # P1 #5: Failed stop_session during _drain_idle_pooled_sessions_for_account raises & restores `ready`
                with self.assertRaises(RuntimeError):
                    sched._drain_idle_pooled_sessions_for_account("audit")
                self.assertEqual(sched.get_session_state("bob-s1")["status"], "ready")

                # Clear failure -> next reap_idle_sessions retries and succeeds!
                fail_flag.unlink()
                reaped_ok = sched.reap_idle_sessions(now_ms=future_ms)
                self.assertEqual(reaped_ok, ["bob-s1"])
                self.assertEqual(sched.get_session_state("bob-s1")["status"], "stopped")

                # Owner writer can stop own idle session with confirm=True; admin can stop another writer's session
                _, bob_s2 = router.dispatch(
                    "POST",
                    "/api/plugins/colab/sessions",
                    body={"name": "bob-s2", "gpu": "T4", "account": "audit"},
                    user=bob,
                )
                self.assertEqual(bob_s2["name"], "bob-s2")
                _, stopped_by_owner = router.dispatch(
                    "POST",
                    "/api/plugins/colab/sessions/bob-s2/stop",
                    body={"confirm": True, "account": "audit"},
                    user=bob,
                )
                self.assertTrue(stopped_by_owner["ok"])

                _, bob_s3 = router.dispatch(
                    "POST",
                    "/api/plugins/colab/sessions",
                    body={"name": "bob-s3", "gpu": "T4", "account": "audit"},
                    user=bob,
                )
                self.assertEqual(bob_s3["name"], "bob-s3")
                _, stopped_by_admin = router.dispatch(
                    "POST",
                    "/api/plugins/colab/sessions/bob-s3/stop",
                    body={"confirm": True, "account": "audit"},
                    user=_admin_user(),
                )
                self.assertTrue(stopped_by_admin["ok"])

                # 3. P1 #4: Startup recovery resets `stopping` pooled sessions back to `ready`
                old_ts = int(time.time() * 1000) - 60_000
                with sched._db_lock:
                    sched._conn.execute(
                        """
                        INSERT INTO colab_pooled_sessions (
                            session_name, account, gpu, tpu, high_mem, status,
                            active_job_id, idle_timeout_s, created_at_ms, last_used_at_ms, stopped_at_ms, created_by
                        ) VALUES ('stuck-stop', 'audit', 'T4', NULL, 0, 'stopping', NULL, 10.0, ?, ?, NULL, 'writer-bob')
                        """,
                        (old_ts, old_ts),
                    )
                    sched._conn.commit()
            finally:
                sched.close()
                store.close()

            # Re-open scheduler on same DB -> `stuck-stop` MUST recover to `ready` with original last_used_at_ms
            recovered = ColabScheduler(prov, db_path=db_file, auto_start=False)
            try:
                pools = {p["name"]: p for p in recovered.list_pooled_sessions(account="audit", include_stopped=True)}
                self.assertEqual(pools["stuck-stop"]["status"], "ready")
                self.assertEqual(pools["stuck-stop"]["lastUsedAt"], old_ts)
            finally:
                recovered.close()


# ---------------------------------------------------------------------------
# Suite 4: SCNet BW1000 Hub HTTP API, Mock Fallback, MCP Tools & Colab Timeout
# ---------------------------------------------------------------------------


def _reader_user() -> AuthContext:
    return AuthContext(
        user_id="test-reader",
        name="Test Reader",
        email="reader@example.local",
        groups=("readers",),
        role="reader",  # type: ignore[arg-type]
        strategy="test",
        authenticated=True,
    )


class TestSCNetHttpApiMcpAndColabTimeout(unittest.TestCase):
    def _start_fake_scnet_server(self, *, fail_upstream: bool = False):
        valid_jwt = _make_jwt(int(time.time() * 1000) + 3_600_000)
        recorded: dict[str, list] = {
            "submit_bodies": [],
            "cancel_queries": [],
            "mkdir_calls": [],
            "queue_paths": [],
            "ls_queries": [],
        }

        def _handler(method: str, path: str, query: dict, headers: dict, body: dict | None):
            low_h = {k.lower(): v for k, v in headers.items()}
            if fail_upstream and path != "/api/user/v3/tokens":
                return 500, {"code": "500", "msg": "upstream cluster error"}

            if path == "/api/user/v3/tokens":
                expected = sign_scnet_request("AK-HTTP", "SK-HTTP", "scnet-demo", low_h["timestamp"])
                if low_h.get("signature") != expected:
                    return 401, {"code": "401", "msg": "bad signature"}
                return 200, {
                    "code": "0",
                    "data": [
                        {"clusterId": "0", "clusterName": "global-skip", "token": valid_jwt},
                        {"clusterId": "201", "clusterName": "cn-bw-alpha", "token": valid_jwt},
                        {"clusterId": "202", "clusterName": "cn-empty-token", "token": ""},
                    ],
                }

            if low_h.get("token") != valid_jwt:
                return 401, {"code": "401", "msg": "missing or invalid token"}

            if path == "/ac/openapi/v2/center":
                return 200, {
                    "code": "0",
                    "data": {
                        "name": "bw-center-alpha",
                        "aiUrls": [{"enable": True, "url": srv.base_url}],
                        "hpcUrls": [{"enable": True, "url": srv.base_url}],
                        "efileUrls": [{"enable": True, "url": srv.base_url}],
                        "clusterUserInfo": {"clusterUserName": "demo_hpc"},
                    },
                }

            if path == "/hpc/openapi/v2/cluster" and method == "GET":
                return 200, {
                    "code": "0",
                    "data": [
                        {"id": "jm-bw-01", "text": "BW1000-Alpha", "jobManagerType": "SLURM"},
                    ],
                }

            if path.startswith("/hpc/openapi/v2/queuenames/users/") and method == "GET":
                recorded["queue_paths"].append((path, query))
                return 200, {
                    "code": "0",
                    "data": [
                        {
                            "queName": "kshdnormal",
                            "queFreeNodes": 8,
                            "queNodes": 32,
                            "queMaxNcpus": 64,
                            "queMaxDcu": 4,
                            "queMaxWallTime": "72:00:00",
                        },
                        {
                            "queName": "xahdnormal",
                            "queFreeNodes": 16,
                            "queNodes": 64,
                            "queMaxNcpus": 64,
                            "queMaxDcu": 0,
                            "queMaxWallTime": "168:00:00",
                        },
                    ],
                }

            if path == "/hpc/openapi/v2/jobs" and method == "GET":
                lim = int(query.get("limit", "50"))
                return 200, {
                    "code": "0",
                    "data": {
                        "total": 2,
                        "list": [
                            {
                                "jobId": "77001",
                                "jobName": "bw1000-train",
                                "queue": "kshdnormal",
                                "jobStatus": "RUNNING",
                                "user": "demo_hpc",
                                "nodeNum": 1,
                                "procNum": 16,
                                "dcuNum": 4,
                                "workDir": "/public/home/demo_hpc/work",
                            },
                            {
                                "jobId": "77002",
                                "jobName": "bw1000-eval",
                                "queue": "kshdnormal",
                                "jobStatus": "PENDING",
                                "user": "demo_hpc",
                                "nodeNum": 1,
                                "procNum": 15,
                                "dcuNum": 1,
                                "workDir": "/public/home/demo_hpc/work",
                            },
                        ][:lim],
                    },
                }

            if path == "/hpc/openapi/v2/apptemplates/BASIC/BASE/job" and method == "POST":
                recorded["submit_bodies"].append(body)
                return 200, {"code": "0", "data": {"jobId": "77999"}}

            if path == "/hpc/openapi/v2/jobs" and method == "DELETE":
                recorded["cancel_queries"].append(body if isinstance(body, dict) else query)
                return 200, {"code": "0", "data": {"cancelled": True}}

            if path == "/efile/openapi/v2/file/list" and method == "GET":
                recorded["ls_queries"].append(query)
                target = query.get("path", "/")
                return 200, {
                    "code": "0",
                    "data": {
                        "total": 2,
                        "fileList": [
                            {"name": "work", "path": f"{target.rstrip('/')}/work", "isDirectory": True, "size": 4096},
                            {"name": "train.sh", "path": f"{target.rstrip('/')}/train.sh", "isDirectory": False, "size": 512},
                        ],
                    },
                }

            if path == "/efile/openapi/v2/file/mkdir" and method == "POST":
                recorded["mkdir_calls"].append((query, body))
                return 200, {"code": "0", "data": {"created": True}}

            return 404, {"code": "404", "msg": f"unhandled {method} {path}"}

        srv = _RealLocalHttpServer(_handler)
        return srv, recorded

    def _build_cloud_and_mcp_host(self, *, scnet_prov: SCNetProvider | None, enable_mock: bool = False):
        bus = EventBus()
        store = TelemetryStore(sqlite_path=":memory:", event_bus=bus)
        reg = PluginRegistry(inline_overrides={})
        host = PluginHost(
            registry=reg,
            event_bus=bus,
            store=store,
            ssh_runner=SshRunner(),
        )
        if scnet_prov is not None:
            host.register_provider(scnet_prov, enabled=True)
        if enable_mock:
            host.register_provider(MockProvider(), enabled=True)
        cloud_mod = CloudModulePlugin()
        mcp_mod = AiMcpModulePlugin()
        host.register_module(cloud_mod, enabled=True)
        host.register_module(mcp_mod, enabled=True)
        router = Router()
        host.mount_module_routes(router)
        return host, router, store

    def test_scnet_http_routes_rbac_bw1000_guard_audit_and_error_mapping(self) -> None:
        srv, recorded = self._start_fake_scnet_server()
        try:
            prov = SCNetProvider(
                user="scnet-demo",
                access_key="AK-HTTP",
                secret_key="SK-HTTP",
                api_base=srv.base_url,
                www_base=srv.base_url,
            )
            # 1. list_regions filters clusterId "0" and empty token, never leaks JWT token
            regions = prov.list_regions()
            self.assertEqual(regions, [{"clusterId": "201", "clusterName": "cn-bw-alpha"}])
            self.assertNotIn("token", regions[0])

            host, router, store = self._build_cloud_and_mcp_host(scnet_prov=prov)
            try:
                viewer = _viewer_user()
                reader = _reader_user()
                writer = _writer_user("writer-alice")
                admin = _admin_user()

                # 2. Unauthenticated -> 401 on all 7 SCNet routes
                for method, path, body in (
                    ("GET", "/api/plugins/cloud/scnet/hpc/clusters", None),
                    ("GET", "/api/plugins/cloud/scnet/hpc/queues", None),
                    ("GET", "/api/plugins/cloud/scnet/hpc/jobs", None),
                    ("POST", "/api/plugins/cloud/scnet/hpc/jobs/submit", {}),
                    ("POST", "/api/plugins/cloud/scnet/hpc/jobs/77001/cancel", {"confirm": True}),
                    ("GET", "/api/plugins/cloud/scnet/efile/ls", None),
                    ("POST", "/api/plugins/cloud/scnet/efile/mkdir", {"clusterId": "201", "path": "/tmp/a"}),
                ):
                    with self.assertRaises(RouteError) as unauth:
                        router.dispatch(method, path, body=body, user=None)
                    self.assertEqual(unauth.exception.status, 401)

                # 3. GET routes work for viewer & reader with auto-discovery when clusterId/jobManagerId omitted
                for u in (viewer, reader):
                    ok_cl, cl_data = router.dispatch("GET", "/api/plugins/cloud/scnet/hpc/clusters", user=u)
                    self.assertTrue(ok_cl)
                    self.assertTrue(cl_data["configured"])
                    self.assertEqual(cl_data["regions"], [{"clusterId": "201", "clusterName": "cn-bw-alpha"}])
                    self.assertEqual(len(cl_data["clusters"]), 1)
                    self.assertEqual(cl_data["clusters"][0]["jobManagerId"], "jm-bw-01")
                    self.assertNotIn("token", json.dumps(cl_data))

                    ok_q, q_data = router.dispatch("GET", "/api/plugins/cloud/scnet/hpc/queues", user=u)
                    self.assertTrue(ok_q)
                    self.assertEqual(q_data["clusterId"], "201")
                    self.assertEqual(q_data["jobManagerId"], "jm-bw-01")
                    self.assertEqual([q["name"] for q in q_data["queues"]], ["kshdnormal", "xahdnormal"])

                    ok_j, j_data = router.dispatch(
                        "GET",
                        "/api/plugins/cloud/scnet/hpc/jobs",
                        query={"limit": "1"},
                        user=u,
                    )
                    self.assertTrue(ok_j)
                    self.assertEqual(len(j_data["jobs"]), 1)
                    self.assertEqual(j_data["jobs"][0]["jobId"], "77001")

                    ok_ls, ls_data = router.dispatch(
                        "GET",
                        "/api/plugins/cloud/scnet/efile/ls",
                        query={"clusterId": "201"},
                        user=u,
                    )
                    self.assertTrue(ok_ls)
                    self.assertEqual(ls_data["path"], "/public/home/demo_hpc")
                    self.assertEqual([e["name"] for e in ls_data["entries"]], ["work", "train.sh"])

                # 4. Strict int validation on limit (invalid -> 400; > 200 clamped)
                for bad_limit in ("abc", "0", "-5", "1.5"):
                    with self.assertRaises(RouteError) as bad_lim_err:
                        router.dispatch(
                            "GET",
                            "/api/plugins/cloud/scnet/hpc/jobs",
                            query={"clusterId": "201", "limit": bad_limit},
                            user=viewer,
                        )
                    self.assertEqual(bad_lim_err.exception.status, 400)

                _, capped_jobs = router.dispatch(
                    "GET",
                    "/api/plugins/cloud/scnet/hpc/jobs",
                    query={"clusterId": "201", "limit": "999"},
                    user=viewer,
                )
                self.assertEqual(capped_jobs["total"], 2)

                # 5. Path traversal on efile/ls & efile/mkdir -> 400
                for bad_path in ("relative/dir", "/public/../etc/passwd"):
                    with self.assertRaises(RouteError) as bad_p:
                        router.dispatch(
                            "GET",
                            "/api/plugins/cloud/scnet/efile/ls",
                            query={"clusterId": "201", "path": bad_path},
                            user=viewer,
                        )
                    self.assertEqual(bad_p.exception.status, 400)

                # 6. Write routes DENIED (403 FORBIDDEN) for viewer & reader
                for ro_user in (viewer, reader):
                    for path, payload in (
                        (
                            "/api/plugins/cloud/scnet/hpc/jobs/submit",
                            {"clusterId": "201", "queue": "kshdnormal", "cmd": "bash run.sh", "workDir": "/public/home/demo_hpc/work"},
                        ),
                        (
                            "/api/plugins/cloud/scnet/hpc/jobs/77001/cancel",
                            {"clusterId": "201", "confirm": True},
                        ),
                        (
                            "/api/plugins/cloud/scnet/efile/mkdir",
                            {"clusterId": "201", "path": "/public/home/demo_hpc/newdir"},
                        ),
                    ):
                        with self.assertRaises(RouteError) as forb:
                            router.dispatch("POST", path, body=payload, user=ro_user)
                        self.assertEqual(forb.exception.status, 403)
                        self.assertEqual(forb.exception.code, "FORBIDDEN")

                # 7. BW1000 ppn < 15 OOM guard returns HTTP 400 with code BW1000_LOW_PPN (no upstream POST!)
                with self.assertRaises(RouteError) as low_ppn_err:
                    router.dispatch(
                        "POST",
                        "/api/plugins/cloud/scnet/hpc/jobs/submit",
                        body={
                            "clusterId": "201",
                            "queue": "kshdnormal",
                            "cmd": "bash train.sh",
                            "workDir": "/public/home/demo_hpc/work",
                            "ppn": 4,
                            "dcu": 1,
                        },
                        user=writer,
                    )
                self.assertEqual(low_ppn_err.exception.status, 400)
                self.assertEqual(low_ppn_err.exception.code, "BW1000_LOW_PPN")
                self.assertIn("ppn >= 15", low_ppn_err.exception.message)
                self.assertEqual(len(recorded["submit_bodies"]), 0)

                # 8. Strict int/bool validation on submit body -> 400
                for bad_submit in (
                    {"clusterId": "201", "queue": "kshdnormal", "cmd": "x", "workDir": "/tmp/w", "nnodes": True},
                    {"clusterId": "201", "queue": "kshdnormal", "cmd": "x", "workDir": "/tmp/w", "dcu": "bad"},
                    {"clusterId": "201", "queue": "kshdnormal", "cmd": "x", "workDir": "/tmp/w", "ppn": 0},
                    {"clusterId": "201", "queue": "kshdnormal", "cmd": "x", "workDir": "/tmp/w", "ppn": 4, "allowLowPpn": "true"},
                ):
                    with self.assertRaises(RouteError) as val_err:
                        router.dispatch("POST", "/api/plugins/cloud/scnet/hpc/jobs/submit", body=bad_submit, user=writer)
                    self.assertEqual(val_err.exception.status, 400)

                # 9. Valid submit by writer (auto-resolving jobManagerId, default ppn=15) succeeds & records audit event
                ok_sub, sub_res = router.dispatch(
                    "POST",
                    "/api/plugins/cloud/scnet/hpc/jobs/submit",
                    body={
                        "clusterId": "201",
                        "queue": "kshdnormal",
                        "cmd": "/public/home/demo_hpc/work/train.sh",
                        "workDir": "/public/home/demo_hpc/work",
                        "jobName": "bw1000-run-1",
                        "dcu": 4,
                    },
                    user=writer,
                )
                self.assertTrue(ok_sub)
                self.assertTrue(sub_res["ok"])
                self.assertEqual(sub_res["jobId"], "77999")
                self.assertEqual(sub_res["ppn"], BW1000_MIN_PPN)
                self.assertEqual(sub_res["jobManagerId"], "jm-bw-01")
                self.assertEqual(len(recorded["submit_bodies"]), 1)

                # 10. Cancel requires strict bool confirm=True; non-True -> 400 CONFIRMATION_REQUIRED
                for bad_confirm in ({}, {"clusterId": "201", "confirm": False}, {"clusterId": "201", "confirm": "true"}, {"clusterId": "201", "confirm": 1}):
                    with self.assertRaises(RouteError) as conf_err:
                        router.dispatch(
                            "POST",
                            "/api/plugins/cloud/scnet/hpc/jobs/77999/cancel",
                            body=bad_confirm,
                            user=writer,
                        )
                    self.assertEqual(conf_err.exception.status, 400)
                    self.assertEqual(conf_err.exception.code, "CONFIRMATION_REQUIRED")
                self.assertEqual(len(recorded["cancel_queries"]), 0)

                ok_can, can_res = router.dispatch(
                    "POST",
                    "/api/plugins/cloud/scnet/hpc/jobs/77999/cancel",
                    body={"clusterId": "201", "confirm": True},
                    user=admin,
                )
                self.assertTrue(ok_can)
                self.assertTrue(can_res["ok"])
                self.assertEqual(len(recorded["cancel_queries"]), 1)

                # 11. efile/mkdir succeeds for writer and records audit event
                ok_mk, mk_res = router.dispatch(
                    "POST",
                    "/api/plugins/cloud/scnet/efile/mkdir",
                    body={"clusterId": "201", "path": "/public/home/demo_hpc/work/run-2"},
                    user=writer,
                )
                self.assertTrue(ok_mk)
                self.assertTrue(mk_res["ok"])
                self.assertEqual(len(recorded["mkdir_calls"]), 1)

                # Verify audit events recorded in TelemetryStore
                events = store.recent_events(limit=20)
                scnet_events = [e for e in events if e.get("source") == "module:cloud:scnet"]
                actions = {e.get("meta", {}).get("action") for e in scnet_events}
                self.assertTrue({"hpc_submit", "hpc_cancel", "efile_mkdir"}.issubset(actions))
            finally:
                store.close()
        finally:
            srv.close()

    def test_scnet_error_mapping_runtime_502_and_missing_provider_503(self) -> None:
        # 1. Missing both scnet and mock providers -> 503 SCNET_UNAVAILABLE
        _, router_missing, store_missing = self._build_cloud_and_mcp_host(scnet_prov=None, enable_mock=False)
        try:
            with self.assertRaises(RouteError) as miss_err:
                router_missing.dispatch("GET", "/api/plugins/cloud/scnet/hpc/clusters", user=_viewer_user())
            self.assertIn(miss_err.exception.status, (404, 503))
        finally:
            store_missing.close()

        # 2. Upstream RuntimeError -> 502 SCNET_UPSTREAM_ERROR
        srv_fail, _ = self._start_fake_scnet_server(fail_upstream=True)
        try:
            prov_fail = SCNetProvider(
                user="scnet-demo",
                access_key="AK-HTTP",
                secret_key="SK-HTTP",
                api_base=srv_fail.base_url,
                www_base=srv_fail.base_url,
            )
            _, router_fail, store_fail = self._build_cloud_and_mcp_host(scnet_prov=prov_fail, enable_mock=False)
            try:
                with self.assertRaises(RouteError) as up_err:
                    router_fail.dispatch(
                        "GET",
                        "/api/plugins/cloud/scnet/hpc/clusters",
                        query={"clusterId": "201"},
                        user=_viewer_user(),
                    )
                self.assertEqual(up_err.exception.status, 502)
                self.assertEqual(up_err.exception.code, "SCNET_UPSTREAM_ERROR")
            finally:
                store_fail.close()
        finally:
            srv_fail.close()

    def test_scnet_mock_fallback_and_five_new_mcp_tools(self) -> None:
        # Mock mode: scnet disabled/unconfigured, mock provider active
        kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always", drain_guard_interval_s=0.0)
        try:
            router = kernel.router
            viewer = _viewer_user()
            writer = _writer_user("writer-bob")
            admin = _admin_user()

            # 1. HTTP mock routes return clean synthetic data (zero RFC1918 IPs, zero U+00B7)
            _, cl_mock = router.dispatch("GET", "/api/plugins/cloud/scnet/hpc/clusters", user=viewer)
            self.assertTrue(cl_mock["configured"])
            self.assertTrue(cl_mock["mock"])
            cid = cl_mock["clusters"][0]["clusterId"]

            _, q_mock = router.dispatch("GET", "/api/plugins/cloud/scnet/hpc/queues", user=viewer)
            self.assertTrue(q_mock["mock"])
            self.assertTrue(any(q["name"] == "kshdnormal" for q in q_mock["queues"]))

            _, jobs_mock = router.dispatch("GET", "/api/plugins/cloud/scnet/hpc/jobs", user=viewer)
            self.assertTrue(jobs_mock["mock"])
            self.assertGreaterEqual(len(jobs_mock["jobs"]), 2)

            _, ls_mock = router.dispatch("GET", "/api/plugins/cloud/scnet/efile/ls", user=viewer)
            self.assertTrue(ls_mock["mock"])
            self.assertTrue(ls_mock["path"].startswith("/public/home/"))

            for payload in (cl_mock, q_mock, jobs_mock, ls_mock):
                dumped = json.dumps(payload, ensure_ascii=False)
                self.assertNotIn("\u00b7", dumped)
                self.assertNotRegex(dumped, r"\b(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+)\b")

            # Mock submit still enforces BW1000 ppn >= 15 guard!
            with self.assertRaises(RouteError) as mock_low:
                router.dispatch(
                    "POST",
                    "/api/plugins/cloud/scnet/hpc/jobs/submit",
                    body={
                        "clusterId": cid,
                        "queue": "kshdnormal",
                        "cmd": "bash demo.sh",
                        "workDir": "/public/home/demo_user/work",
                        "ppn": 4,
                        "dcu": 1,
                    },
                    user=writer,
                )
            self.assertEqual(mock_low.exception.status, 400)
            self.assertEqual(mock_low.exception.code, "BW1000_LOW_PPN")

            # Mock mkdir + ls reflects newly created directory
            _, mk_mock = router.dispatch(
                "POST",
                "/api/plugins/cloud/scnet/efile/mkdir",
                body={"clusterId": cid, "path": "/public/home/demo_user/work/exp-99"},
                user=writer,
            )
            self.assertTrue(mk_mock["ok"])
            _, ls_after = router.dispatch(
                "GET",
                "/api/plugins/cloud/scnet/efile/ls",
                query={"clusterId": cid, "path": "/public/home/demo_user/work"},
                user=viewer,
            )
            self.assertTrue(any(e["name"] == "exp-99" for e in ls_after["entries"]))

            # 2. MCP tool inventory: 32 tools (15 read, 11 write, 6 admin) + accurate annotations
            self.assertEqual(len(MCP_TOOL_SPECS), 32)
            read_specs = [s for s in MCP_TOOL_SPECS if s["access"] == "read"]
            write_specs = [s for s in MCP_TOOL_SPECS if s["access"] == "write"]
            admin_specs = [s for s in MCP_TOOL_SPECS if s["access"] == "admin"]
            self.assertEqual(len(read_specs), 15)
            self.assertEqual(len(write_specs), 11)
            self.assertEqual(len(admin_specs), 6)

            specs_by_name = {s["name"]: s for s in MCP_TOOL_SPECS}
            for ro_tool in ("scnet_hpc_queues", "scnet_hpc_jobs", "scnet_efile_ls"):
                self.assertEqual(specs_by_name[ro_tool]["access"], "read")
                self.assertTrue(specs_by_name[ro_tool]["annotations"]["readOnlyHint"])
                self.assertFalse(specs_by_name[ro_tool]["annotations"]["destructiveHint"])
                self.assertTrue(specs_by_name[ro_tool]["annotations"]["openWorldHint"])

            self.assertEqual(specs_by_name["scnet_hpc_submit"]["access"], "write")
            self.assertFalse(specs_by_name["scnet_hpc_submit"]["annotations"]["readOnlyHint"])
            self.assertFalse(specs_by_name["scnet_hpc_submit"]["annotations"]["destructiveHint"])
            self.assertTrue(specs_by_name["scnet_hpc_submit"]["annotations"]["openWorldHint"])

            self.assertEqual(specs_by_name["scnet_hpc_cancel"]["access"], "write")
            self.assertFalse(specs_by_name["scnet_hpc_cancel"]["annotations"]["readOnlyHint"])
            self.assertTrue(specs_by_name["scnet_hpc_cancel"]["annotations"]["destructiveHint"])
            self.assertTrue(specs_by_name["scnet_hpc_cancel"]["annotations"]["openWorldHint"])

            # 3. Execute all 5 new MCP tools with RBAC & safety guards
            res_q = execute_mcp_tool(router, "scnet_hpc_queues", {}, viewer, validate_args=True)
            self.assertFalse(res_q["isError"])
            q_payload = json.loads(res_q["content"][0]["text"])
            self.assertTrue(q_payload["configured"])
            self.assertGreaterEqual(len(q_payload["clusters"]), 1)
            self.assertGreaterEqual(len(q_payload["queues"]), 1)

            res_j = execute_mcp_tool(router, "scnet_hpc_jobs", {"limit": 5}, viewer, validate_args=True)
            self.assertFalse(res_j["isError"])
            j_payload = json.loads(res_j["content"][0]["text"])
            self.assertGreaterEqual(len(j_payload["jobs"]), 2)

            res_ls = execute_mcp_tool(
                router,
                "scnet_efile_ls",
                {"clusterId": cid, "path": "/public/home/demo_user"},
                viewer,
                validate_args=True,
            )
            self.assertFalse(res_ls["isError"])
            ls_payload = json.loads(res_ls["content"][0]["text"])
            self.assertTrue(any(e["name"] == "work" for e in ls_payload["entries"]))

            # Viewer/reader DENIED on write MCP tools
            for ro_u in (viewer, _reader_user()):
                denied_sub = execute_mcp_tool(
                    router,
                    "scnet_hpc_submit",
                    {
                        "clusterId": cid,
                        "queue": "kshdnormal",
                        "cmd": "bash demo.sh",
                        "workDir": "/public/home/demo_user/work",
                    },
                    ro_u,
                    validate_args=True,
                )
                self.assertTrue(denied_sub["isError"])
                self.assertEqual(json.loads(denied_sub["content"][0]["text"])["code"], "FORBIDDEN")

            # Writer hitting BW1000 ppn < 15 guard via MCP gets BW1000_LOW_PPN error
            low_mcp = execute_mcp_tool(
                router,
                "scnet_hpc_submit",
                {
                    "clusterId": cid,
                    "queue": "kshdnormal",
                    "cmd": "bash demo.sh",
                    "workDir": "/public/home/demo_user/work",
                    "ppn": 4,
                    "dcu": 1,
                },
                writer,
                validate_args=True,
            )
            self.assertTrue(low_mcp["isError"])
            self.assertEqual(json.loads(low_mcp["content"][0]["text"])["code"], "BW1000_LOW_PPN")

            # Writer valid MCP submit -> returns new jobId
            ok_mcp_sub = execute_mcp_tool(
                router,
                "scnet_hpc_submit",
                {
                    "clusterId": cid,
                    "queue": "kshdnormal",
                    "cmd": "bash demo.sh",
                    "workDir": "/public/home/demo_user/work",
                    "jobName": "mcp-bw1000-job",
                    "dcu": 2,
                },
                writer,
                validate_args=True,
            )
            self.assertFalse(ok_mcp_sub["isError"])
            submitted_payload = json.loads(ok_mcp_sub["content"][0]["text"])
            self.assertTrue(submitted_payload["ok"])
            self.assertEqual(submitted_payload["ppn"], BW1000_MIN_PPN)
            new_jid = submitted_payload["jobId"]

            # MCP cancel without confirm=True -> CONFIRMATION_REQUIRED
            no_conf = execute_mcp_tool(
                router,
                "scnet_hpc_cancel",
                {"clusterId": cid, "jobId": new_jid},
                writer,
                validate_args=True,
            )
            self.assertTrue(no_conf["isError"])
            self.assertEqual(json.loads(no_conf["content"][0]["text"])["code"], "CONFIRMATION_REQUIRED")

            # MCP cancel with confirm=True -> succeeds
            ok_conf = execute_mcp_tool(
                router,
                "scnet_hpc_cancel",
                {"clusterId": cid, "jobId": new_jid, "confirm": True},
                writer,
                validate_args=True,
            )
            self.assertFalse(ok_conf["isError"])
            self.assertTrue(json.loads(ok_conf["content"][0]["text"])["ok"])

            # Dynamic SKILL.md and /api/ai/config reflect 32 tools
            _, ai_cfg = router.dispatch("GET", "/api/ai/config", user=admin)
            self.assertEqual(ai_cfg["toolsCount"], 32)
            _, skill_json = router.dispatch("GET", "/api/ai/skill", query={"format": "json"}, user=admin)
            md = skill_json["markdown"]
            self.assertIn("Available MCP Tools (32)", md)
            for tname in ("scnet_hpc_queues", "scnet_hpc_jobs", "scnet_hpc_submit", "scnet_hpc_cancel", "scnet_efile_ls"):
                self.assertIn(tname, md)
        finally:
            kernel.stop()

    def test_colab_create_session_uses_minimum_210s_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_cli = _write_fake_colab_cli(tmp_path)
            cfg_dir = tmp_path / "acct-timeout"
            _write_oauth_token(cfg_dir, ccu_balance=80.0, burn_rate=1.5)

            recorded_timeouts: list[tuple[list[str], float | None]] = []

            class _TimeoutSpyColabProvider(ColabProvider):
                def run_cli(self, args, *, account=None, timeout_s=None, allow_json_fallback=False):
                    recorded_timeouts.append((list(args), timeout_s))
                    return super().run_cli(
                        args,
                        account=account,
                        timeout_s=timeout_s,
                        allow_json_fallback=allow_json_fallback,
                    )

            # Case 1: default 60s provider timeout -> create_session raises floor to 210.0s
            prov_short = _TimeoutSpyColabProvider(
                binary=str(fake_cli),
                default_account="main",
                accounts={"main": {"configDir": str(cfg_dir), "maxConcurrency": 2}},
                timeout_s=60.0,
            )
            created1 = prov_short.create_session("g4-session-1", gpu="G4", account="main")
            self.assertTrue(created1["ok"])
            new_calls_1 = [t for args, t in recorded_timeouts if args and args[0] == "new"]
            self.assertEqual(len(new_calls_1), 1)
            self.assertIsNotNone(new_calls_1[0])
            self.assertGreaterEqual(float(new_calls_1[0]), 210.0)
            self.assertEqual(float(new_calls_1[0]), 210.0)

            # Case 2: longer explicit timeout (300s) is preserved (not downgraded to 210s)
            recorded_timeouts.clear()
            prov_long = _TimeoutSpyColabProvider(
                binary=str(fake_cli),
                default_account="main",
                accounts={"main": {"configDir": str(cfg_dir), "maxConcurrency": 2}},
                timeout_s=300.0,
            )
            created2 = prov_long.create_session("g4-session-2", gpu="G4", account="main")
            self.assertTrue(created2["ok"])
            new_calls_2 = [t for args, t in recorded_timeouts if args and args[0] == "new"]
            self.assertEqual(len(new_calls_2), 1)
            self.assertEqual(float(new_calls_2[0]), 300.0)

    def test_colab_m2a_auth_get_routes_cancel_ownership_pooled_script_and_toctou_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_cli = _write_fake_colab_cli(tmp_path)
            cfg_dir = tmp_path / "acct-m2a"
            _write_oauth_token(cfg_dir, ccu_balance=80.0, burn_rate=1.0)
            allowed_dir = tmp_path / "scripts"
            allowed_dir.mkdir()
            local_script = allowed_dir / "train.py"
            local_script.write_text("print('local')\n", encoding="utf-8")

            prov = ColabProvider(
                binary=str(fake_cli),
                default_account="m2a",
                accounts={"m2a": {"configDir": str(cfg_dir), "maxConcurrency": 1}},
            )
            sched = ColabScheduler(
                prov,
                db_path=":memory:",
                allowed_script_roots=[allowed_dir],
                auto_start=False,
            )
            store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
            host = PluginHost(
                registry=PluginRegistry(inline_overrides={}),
                event_bus=EventBus(),
                store=store,
                ssh_runner=SshRunner(),
            )
            host.register_provider(prov, enabled=True)
            router = Router()
            ColabModulePlugin(provider=prov, scheduler=sched).register_routes(
                router,
                PluginContext(host, "modules", "colab"),
            )
            bob = _writer_user("writer-bob")
            carol = _writer_user("writer-carol")
            admin = _admin_user()
            try:
                # 1. Explicit _require_authenticated on ALL 4 GET routes -> 401 when user=None
                for get_path in (
                    "/api/plugins/colab/status",
                    "/api/plugins/colab/sessions",
                    "/api/plugins/colab/jobs",
                    "/api/plugins/colab/jobs/nonexistent/logs",
                ):
                    with self.assertRaises(RouteError) as unauth_err:
                        router.dispatch("GET", get_path, user=None)
                    self.assertEqual(unauth_err.exception.status, 401, get_path)

                # 2. mode="pooled" + local script path rejected cleanly with 400 INVALID_REQUEST
                with self.assertRaises(RouteError) as pooled_script_err:
                    router.dispatch(
                        "POST",
                        "/api/plugins/colab/jobs/submit",
                        body={
                            "mode": "pooled",
                            "script": str(local_script),
                            "account": "m2a",
                        },
                        user=bob,
                    )
                self.assertEqual(pooled_script_err.exception.status, 400)
                self.assertEqual(pooled_script_err.exception.code, "INVALID_REQUEST")
                self.assertIn("ephemeral", pooled_script_err.exception.message.lower())

                # 3. Ownership check on cancel_job: carol CANNOT cancel bob's job (403); bob & admin CAN
                _, bob_job = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={
                        "mode": "ephemeral",
                        "command": "print('bob-work')",
                        "args": ["--sleep", "10.0"],
                        "account": "m2a",
                    },
                    user=bob,
                )
                bob_jid = bob_job["job"]["jobId"]

                with self.assertRaises(RouteError) as carol_cancel_err:
                    router.dispatch(
                        "POST",
                        f"/api/plugins/colab/jobs/{bob_jid}/cancel",
                        body={"confirm": True},
                        user=carol,
                    )
                self.assertEqual(carol_cancel_err.exception.status, 403)
                self.assertEqual(carol_cancel_err.exception.code, "FORBIDDEN")

                # Owner bob CAN cancel his own job
                _, bob_cancel_ok = router.dispatch(
                    "POST",
                    f"/api/plugins/colab/jobs/{bob_jid}/cancel",
                    body={"confirm": True},
                    user=bob,
                )
                self.assertEqual(bob_cancel_ok["job"]["status"], "cancelled")

                # Admin CAN cancel bob's job
                _, bob_job2 = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={
                        "mode": "ephemeral",
                        "command": "print('bob-work-2')",
                        "args": ["--sleep", "10.0"],
                        "account": "m2a",
                    },
                    user=bob,
                )
                _, adm_cancel_ok = router.dispatch(
                    "POST",
                    f"/api/plugins/colab/jobs/{bob_job2['job']['jobId']}/cancel",
                    body={"confirm": True},
                    user=admin,
                )
                self.assertEqual(adm_cancel_ok["job"]["status"], "cancelled")

                # 4. TOCTOU serialization: concurrent create_session calls on maxConcurrency=1
                #    with real CLI delay -> EXACTLY 1 succeeds, 1 fails with 409, and only 1 live session!
                (cfg_dir / "new_delay_s").write_text("0.25", encoding="utf-8")
                barrier = threading.Barrier(2)
                outcomes: list[tuple[str, Any]] = []
                out_lock = threading.Lock()

                def _race_create(idx: int) -> None:
                    barrier.wait(timeout=5.0)
                    try:
                        res = router.dispatch(
                            "POST",
                            "/api/plugins/colab/sessions",
                            body={"name": f"race-s-{idx}", "gpu": "T4", "account": "m2a"},
                            user=bob,
                        )[1]
                        with out_lock:
                            outcomes.append(("ok", res["name"]))
                    except RouteError as exc:
                        with out_lock:
                            outcomes.append(("err", (exc.status, exc.code)))

                t1 = threading.Thread(target=_race_create, args=(1,))
                t2 = threading.Thread(target=_race_create, args=(2,))
                t1.start()
                t2.start()
                t1.join(timeout=15.0)
                t2.join(timeout=15.0)

                ok_names = [v for kind, v in outcomes if kind == "ok"]
                err_items = [v for kind, v in outcomes if kind == "err"]
                self.assertEqual(len(ok_names), 1, outcomes)
                self.assertEqual(len(err_items), 1, outcomes)
                self.assertEqual(err_items[0], (409, "CONCURRENCY_LIMIT_EXCEEDED"))
                self.assertEqual(len(prov.list_active_sessions_for_account("m2a")), 1)

                # Clean up winning session before racing create_session vs submit_job(rejectIfBusy=True)
                router.dispatch(
                    "POST",
                    f"/api/plugins/colab/sessions/{ok_names[0]}/stop",
                    body={"confirm": True, "account": "m2a"},
                    user=bob,
                )

                race2_outcomes: list[tuple[str, Any]] = []
                create_started = threading.Event()
                orig_create = prov.create_session

                def _signaling_create(*a, **kw):
                    create_started.set()
                    return orig_create(*a, **kw)

                prov.create_session = _signaling_create  # type: ignore[method-assign]
                try:
                    def _do_create() -> None:
                        try:
                            res = router.dispatch(
                                "POST",
                                "/api/plugins/colab/sessions",
                                body={"name": "race-vs-job", "gpu": "T4", "account": "m2a"},
                                user=bob,
                            )[1]
                            with out_lock:
                                race2_outcomes.append(("create_ok", res["name"]))
                        except RouteError as exc:
                            with out_lock:
                                race2_outcomes.append(("create_err", exc.status))

                    tc = threading.Thread(target=_do_create)
                    tc.start()
                    self.assertTrue(create_started.wait(timeout=5.0))
                    # While create_session is actively provisioning in-flight, submit_job(rejectIfBusy=True)
                    # MUST observe the pending reservation and fail immediately with 429!
                    with self.assertRaises(RouteError) as busy_err:
                        router.dispatch(
                            "POST",
                            "/api/plugins/colab/jobs/submit",
                            body={
                                "mode": "ephemeral",
                                "command": "print('raced')",
                                "account": "m2a",
                                "rejectIfBusy": True,
                            },
                            user=bob,
                        )
                    self.assertEqual(busy_err.exception.status, 429)
                    self.assertEqual(busy_err.exception.code, "CONCURRENCY_LIMIT_EXCEEDED")
                    tc.join(timeout=15.0)
                    self.assertEqual(race2_outcomes, [("create_ok", "race-vs-job")])
                finally:
                    prov.create_session = orig_create  # type: ignore[method-assign]
            finally:
                sched.close()
                store.close()

    def test_round2_colab_session_dispatch_pooled_isolation_and_inlock_cancel(self) -> None:
        """Round-2 regression: create_session dispatch, pooled owner isolation, in-lock cancel_job, and Hygon live discovery."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_cli = _write_fake_colab_cli(tmp_path)
            cfg_dir = tmp_path / "acct-r2"
            _write_oauth_token(cfg_dir, ccu_balance=80.0, burn_rate=1.0)

            prov = ColabProvider(
                binary=str(fake_cli),
                default_account="r2acct",
                accounts={"r2acct": {"configDir": str(cfg_dir), "maxConcurrency": 1}},
            )
            sched = ColabScheduler(
                prov,
                db_path=":memory:",
                auto_start=False,
            )
            store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
            host = PluginHost(
                registry=PluginRegistry(inline_overrides={}),
                event_bus=EventBus(),
                store=store,
                ssh_runner=SshRunner(),
            )
            host.register_provider(prov, enabled=True)
            router = Router()
            ColabModulePlugin(provider=prov, scheduler=sched).register_routes(
                router,
                PluginContext(host, "modules", "colab"),
            )
            alice = _writer_user("alice")
            bob = _writer_user("bob")
            admin = _admin_user()
            try:
                # 1. create_session() success MUST NOT dispatch a queued job while the new session is active;
                #    only failure or stopping the session dispatches queued jobs!
                (cfg_dir / "new_delay_s").write_text("0.20", encoding="utf-8")
                create_started = threading.Event()
                orig_create = prov.create_session

                def _sig_create(*a, **kw):
                    create_started.set()
                    return orig_create(*a, **kw)

                prov.create_session = _sig_create  # type: ignore[method-assign]
                created_box: list[dict] = []
                queued_job_box: list[dict] = []
                try:
                    def _run_create() -> None:
                        _, res = router.dispatch(
                            "POST",
                            "/api/plugins/colab/sessions",
                            body={"name": "alice-live-sess", "gpu": "T4", "account": "r2acct"},
                            user=alice,
                        )
                        created_box.append(res)

                    t_cr = threading.Thread(target=_run_create)
                    t_cr.start()
                    self.assertTrue(create_started.wait(timeout=5.0))

                    # Submit a job while create_session holds the pending slot -> stays queued
                    _, qj = router.dispatch(
                        "POST",
                        "/api/plugins/colab/jobs/submit",
                        body={
                            "mode": "ephemeral",
                            "command": "print('after-stop')",
                            "account": "r2acct",
                        },
                        user=alice,
                    )
                    queued_job_box.append(qj["job"])
                    self.assertEqual(qj["job"]["status"], "queued")
                    t_cr.join(timeout=15.0)
                    self.assertEqual(len(created_box), 1)
                finally:
                    prov.create_session = orig_create  # type: ignore[method-assign]
                    (cfg_dir / "new_delay_s").unlink(missing_ok=True)

                # Immediately after create_session succeeded, queued job MUST STILL be queued (not crashed/dispatched!)
                time.sleep(0.15)
                q_after_create = sched.get_job(queued_job_box[0]["jobId"])
                assert q_after_create is not None
                self.assertEqual(
                    q_after_create["status"],
                    "queued",
                    f"Successful create_session must NOT dispatch queued job: {q_after_create}",
                )

                # Stopping alice-live-sess frees the account and immediately dispatches the queued job -> completed!
                router.dispatch(
                    "POST",
                    "/api/plugins/colab/sessions/alice-live-sess/stop",
                    body={"confirm": True, "account": "r2acct"},
                    user=alice,
                )
                done_q = sched.wait_for_job(queued_job_box[0]["jobId"], timeout_s=15.0)
                self.assertEqual(done_q["status"], "completed", done_q)

                # 2. Pooled session isolation:
                #    Alice creates pooled session `alice-pool` with idleTimeoutSeconds=600.
                _, alice_pool = router.dispatch(
                    "POST",
                    "/api/plugins/colab/sessions",
                    body={
                        "name": "alice-pool",
                        "gpu": "T4",
                        "account": "r2acct",
                        "pooled": True,
                        "idleTimeoutSeconds": 600,
                    },
                    user=alice,
                )
                self.assertEqual(alice_pool["name"], "alice-pool")

                # Bob explicitly targeting Alice's pooled sessionName MUST be rejected with 403 FORBIDDEN!
                with self.assertRaises(RouteError) as bob_explicit_err:
                    router.dispatch(
                        "POST",
                        "/api/plugins/colab/jobs/submit",
                        body={
                            "mode": "pooled",
                            "command": "echo hijack",
                            "account": "r2acct",
                            "sessionName": "alice-pool",
                            "idleTimeoutSeconds": 1,
                        },
                        user=bob,
                    )
                self.assertEqual(bob_explicit_err.exception.status, 403)
                self.assertEqual(bob_explicit_err.exception.code, "FORBIDDEN")

                # Bob submitting pooled job WITHOUT sessionName MUST NOT reuse or mutate or stop Alice's pooled session!
                _, bob_auto = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={
                        "mode": "pooled",
                        "command": "echo bob-auto",
                        "account": "r2acct",
                        "gpu": "T4",
                        "idleTimeoutSeconds": 5,
                    },
                    user=bob,
                )
                bob_done = sched.wait_for_job(bob_auto["job"]["jobId"], timeout_s=10.0)
                self.assertEqual(bob_done["status"], "failed", bob_done)
                self.assertIsNone(bob_done["sessionName"])
                # Verify Alice's pooled session is still ready with original idleTimeoutSeconds=600!
                pools = sched.list_pooled_sessions(account="r2acct", include_stopped=True)
                ap = next(p for p in pools if p["name"] == "alice-pool")
                self.assertEqual(ap["status"], "ready")
                self.assertEqual(ap["idleTimeoutSeconds"], 600.0)

                # Alice submitting pooled job WITHOUT sessionName DOES reuse her own `alice-pool`!
                _, alice_reuse = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={
                        "mode": "pooled",
                        "command": "echo alice-reused",
                        "account": "r2acct",
                        "gpu": "T4",
                    },
                    user=alice,
                )
                alice_done = sched.wait_for_job(alice_reuse["job"]["jobId"], timeout_s=10.0)
                self.assertEqual(alice_done["status"], "completed", alice_done)
                self.assertEqual(alice_done["sessionName"], "alice-pool")

                # 3. cancel_job(stopSession=True) performs ownership verification INSIDE ColabScheduler._state_lock
                #    Verify bob cannot cancel+stop alice's running pooled job directly via scheduler OR router!
                _, alice_long = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={
                        "mode": "pooled",
                        "command": "python -c 'import time; time.sleep(10)'",
                        "args": ["--sleep", "10.0"],
                        "account": "r2acct",
                        "sessionName": "alice-pool",
                    },
                    user=alice,
                )
                alice_long_id = alice_long["job"]["jobId"]

                with self.assertRaises(RouteError) as bob_stop_err:
                    router.dispatch(
                        "POST",
                        f"/api/plugins/colab/jobs/{alice_long_id}/cancel",
                        body={"confirm": True, "stopSession": True},
                        user=bob,
                    )
                self.assertEqual(bob_stop_err.exception.status, 403)
                self.assertEqual(bob_stop_err.exception.code, "FORBIDDEN")

                # Admin CAN cancel+stop Alice's pooled job & session cleanly
                _, adm_stop_res = router.dispatch(
                    "POST",
                    f"/api/plugins/colab/jobs/{alice_long_id}/cancel",
                    body={"confirm": True, "stopSession": True},
                    user=admin,
                )
                self.assertEqual(adm_stop_res["job"]["status"], "cancelled")
                self.assertTrue(adm_stop_res.get("sessionStopped"))
            finally:
                sched.close()
                store.close()

        # 4. Hygon DCU TelemetryStore.get_known_real_gpu_indices activates dynamic `-d <healthy_idxs>`
        #    on live-discovered DCUs WITHOUT static gpuCount or physicalToSlurmIndex!
        with tempfile.TemporaryDirectory() as tmp2:
            tmp_path2 = Path(tmp2)
            argv_log2 = tmp_path2 / "dcu_live_argv.log"
            fake_ssh_py2 = tmp_path2 / "_fake_dcu_live_ssh.py"
            all_cards_payload = {
                "card0": {
                    "DCU use (%)": "12",
                    "VRAM Total Memory (B)": "68719476736",
                    "VRAM Total Used Memory (B)": "2147483648",
                    "Unique ID": "0xbw-0",
                    "Card series": "BW1000",
                },
                "card1": {
                    "DCU use (%)": "0",
                    "VRAM Total Memory (B)": "68719476736",
                    "VRAM Total Used Memory (B)": "0",
                    "Unique ID": "0xbw-1",
                    "Card series": "BW1000",
                },
                "card2": {
                    "DCU use (%)": "55",
                    "VRAM Total Memory (B)": "68719476736",
                    "VRAM Total Used Memory (B)": "8589934592",
                    "Unique ID": "0xbw-2",
                    "Card series": "BW1000",
                },
            }
            healthy_only_payload = {"card0": all_cards_payload["card0"], "card2": all_cards_payload["card2"]}
            fake_ssh_py2.write_text(
                "import json, pathlib, sys\n"
                "cmdline = ' '.join(sys.argv[1:])\n"
                f"with pathlib.Path({str(argv_log2)!r}).open('a', encoding='utf-8') as f:\n"
                "    f.write(cmdline + '\\n')\n"
                "if '-d 0 2' in cmdline:\n"
                f"    print(json.dumps({healthy_only_payload!r}))\n"
                "else:\n"
                f"    print(json.dumps({all_cards_payload!r}))\n"
                "print('---REXP-PS---:0')\n",
                encoding="utf-8",
            )
            if os.name == "nt":
                ssh_shim2 = tmp_path2 / "dcu_live_ssh.cmd"
                ssh_shim2.write_text(f'@echo off\r\n"{sys.executable}" "{fake_ssh_py2}" %*\r\n', encoding="utf-8")
            else:
                ssh_shim2 = tmp_path2 / "dcu_live_ssh"
                ssh_shim2.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake_ssh_py2}" "$@"\n', encoding="utf-8")
                ssh_shim2.chmod(0o755)

            store2 = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
            ssh_runner2 = SshRunner(binary=str(ssh_shim2))
            host2 = PluginHost(
                registry=PluginRegistry(inline_overrides={}),
                event_bus=EventBus(),
                store=store2,
                ssh_runner=ssh_runner2,
            )
            node2 = store2.upsert_node(
                {
                    "id": "node-bw-dynamic",
                    "name": "BW1000 Dynamic Discovery",
                    "provider": "static-ssh",
                    "accelerator": "dcu",
                    "excludedGpus": [1],
                    "excludedGpuReasons": {"1": "bad_hbm"},
                    "ssh": {"host": "198.51.100.68", "user": "tester"},
                }
            )
            ctx2 = PluginContext(host2, "collectors", "hygon-dcu")
            coll2 = HygonDcuCollector()
            try:
                # Cold start: TelemetryStore has synthetic placeholder for card 1 only -> known real GPUs MUST be []
                self.assertEqual(store2.get_known_real_gpu_indices("node-bw-dynamic"), [])
                self.assertNotIn("gpus", store2.get_node("node-bw-dynamic") or {})

                # Poll 1: initial discovery runs WITHOUT -d (not falsely skipped as all_excluded!)
                g1, _ = coll2.poll_once(node2, ctx2)
                self.assertEqual([g["index"] for g in g1], [0, 1, 2])
                self.assertTrue(g1[1]["excluded"])
                lines1 = argv_log2.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines1), 1)
                self.assertNotIn("-d ", lines1[0])

                # After Poll 1, TelemetryStore.get_known_real_gpu_indices reports live-discovered GPUs!
                self.assertEqual(store2.get_known_real_gpu_indices("node-bw-dynamic"), [0, 1, 2])

                # Poll 2: dynamic `-d 0 2` shielding activates automatically!
                g2, _ = coll2.poll_once(node2, ctx2)
                self.assertEqual([g["index"] for g in g2], [0, 1, 2])
                self.assertTrue(g2[1]["excluded"])
                self.assertEqual(g2[1]["excludedReason"], "bad_hbm")
                lines2 = argv_log2.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines2), 2)
                self.assertIn("-d 0 2", lines2[1])

                # Synthetic placeholder for card 1 from Poll 2 must NOT shrink monotonic known_real_gpu_indices (P1-22)
                self.assertEqual(store2.get_known_real_gpu_indices("node-bw-dynamic"), [0, 1, 2])
            finally:
                ssh_runner2.stop_all()
                store2.close()

        # 5. P1-22 regression: transient omission in filtered `-d` output NEVER permanently shrinks known GPUs,
        #    and `_seen_real_gpu_indices` persists across TelemetryStore SQLite restarts!
        with tempfile.TemporaryDirectory() as tmp3:
            tmp_path3 = Path(tmp3)
            db_path3 = tmp_path3 / "telemetry_monotonic.db"
            argv_log3 = tmp_path3 / "dcu_mono_argv.log"
            mode_file3 = tmp_path3 / "mode.txt"
            mode_file3.write_text("full", encoding="utf-8")
            fake_ssh_py3 = tmp_path3 / "_fake_dcu_mono_ssh.py"
            fake_ssh_py3.write_text(
                "import json, pathlib, sys\n"
                "cmdline = ' '.join(sys.argv[1:])\n"
                f"with pathlib.Path({str(argv_log3)!r}).open('a', encoding='utf-8') as f:\n"
                "    f.write(cmdline + '\\n')\n"
                f"mode = pathlib.Path({str(mode_file3)!r}).read_text(encoding='utf-8').strip()\n"
                f"all_cards = {all_cards_payload!r}\n"
                "if mode == 'omit_card2':\n"
                "    print(json.dumps({'card0': all_cards['card0']}))\n"
                "elif '-d 0 2' in cmdline:\n"
                "    print(json.dumps({'card0': all_cards['card0'], 'card2': all_cards['card2']}))\n"
                "else:\n"
                "    print(json.dumps(all_cards))\n"
                "print('---REXP-PS---:0')\n",
                encoding="utf-8",
            )
            if os.name == "nt":
                ssh_shim3 = tmp_path3 / "dcu_mono_ssh.cmd"
                ssh_shim3.write_text(f'@echo off\r\n"{sys.executable}" "{fake_ssh_py3}" %*\r\n', encoding="utf-8")
            else:
                ssh_shim3 = tmp_path3 / "dcu_mono_ssh"
                ssh_shim3.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake_ssh_py3}" "$@"\n', encoding="utf-8")
                ssh_shim3.chmod(0o755)

            node_spec3 = {
                "id": "node-bw-mono",
                "name": "BW1000 Monotonic",
                "provider": "static-ssh",
                "accelerator": "dcu",
                "excludedGpus": [1],
                "excludedGpuReasons": {"1": "bad_hbm"},
                "ssh": {"host": "198.51.100.69", "user": "tester"},
            }
            store3 = TelemetryStore(sqlite_path=db_path3, event_bus=EventBus())
            ssh_runner3 = SshRunner(binary=str(ssh_shim3))
            host3 = PluginHost(
                registry=PluginRegistry(inline_overrides={}),
                event_bus=EventBus(),
                store=store3,
                ssh_runner=ssh_runner3,
            )
            node3 = store3.upsert_node(node_spec3)
            ctx3 = PluginContext(host3, "collectors", "hygon-dcu")
            coll3 = HygonDcuCollector()
            try:
                # Poll 1: full discovery sees cards 0, 1, 2
                coll3.poll_once(node3, ctx3)
                self.assertEqual(store3.get_known_real_gpu_indices("node-bw-mono"), [0, 1, 2])

                # Poll 2: card 2 transiently drops from `-d 0 2` output -> only card 0 returned
                mode_file3.write_text("omit_card2", encoding="utf-8")
                g_drop, _ = coll3.poll_once(node3, ctx3)
                self.assertEqual([g["index"] for g in g_drop], [0, 1])
                # Monotonic set STILL retains [0, 1, 2]!
                self.assertEqual(store3.get_known_real_gpu_indices("node-bw-mono"), [0, 1, 2])

                # Poll 3: next command MUST STILL include `-d 0 2` so card 2 recovers immediately!
                mode_file3.write_text("normal", encoding="utf-8")
                g_rec, _ = coll3.poll_once(node3, ctx3)
                self.assertEqual([g["index"] for g in g_rec], [0, 1, 2])
                argv_lines3 = argv_log3.read_text(encoding="utf-8").splitlines()
                self.assertIn("-d 0 2", argv_lines3[-1])
            finally:
                ssh_runner3.stop_all()
                store3.close()

            # Reload fresh TelemetryStore from same SQLite DB -> persisted monotonic set survives restart!
            store3_reloaded = TelemetryStore(sqlite_path=db_path3, event_bus=EventBus())
            try:
                store3_reloaded.upsert_node(node_spec3)
                self.assertEqual(store3_reloaded.get_known_real_gpu_indices("node-bw-mono"), [0, 1, 2])
            finally:
                store3_reloaded.close()

    def test_p1_9_and_p1_13_colab_logs_ownership_and_composite_account_session_key(self) -> None:
        """P1-9 & P1-13 regressions: non-admin cannot read another user's Colab job logs (403); same-named sessions across accounts are keyed by (account, session) and cannot be hijacked."""
        import sqlite3

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_x = root / "cfg-x"
            cfg_y = root / "cfg-y"
            _write_oauth_token(cfg_x, ccu_balance=80.0, burn_rate=1.0)
            _write_oauth_token(cfg_y, ccu_balance=80.0, burn_rate=1.0)
            fake_bin = _write_fake_colab_cli(root)

            prov = ColabProvider(
                binary=str(fake_bin),
                accounts={
                    "acct-x": {"configDir": str(cfg_x), "maxConcurrency": 2},
                    "acct-y": {"configDir": str(cfg_y), "maxConcurrency": 2},
                },
                default_account="acct-x",
            )
            db_path = root / "colab_composite.db"

            # Seed a legacy single-PK SQLite DB first to verify seamless migration to composite (account, session_name) PK!
            legacy_conn = sqlite3.connect(str(db_path))
            legacy_conn.executescript(
                """
                CREATE TABLE colab_session_owners (
                    session_name TEXT PRIMARY KEY,
                    account TEXT NOT NULL,
                    created_by TEXT,
                    created_at_ms INTEGER NOT NULL
                );
                INSERT INTO colab_session_owners (session_name, account, created_by, created_at_ms)
                VALUES ('legacy-sess', 'acct-x', 'writer-bob', 1000);
                """
            )
            legacy_conn.commit()
            legacy_conn.close()

            sched = ColabScheduler(prov, db_path=db_path, auto_start=False)
            store = TelemetryStore(sqlite_path=":memory:", event_bus=EventBus())
            host = PluginHost(
                registry=PluginRegistry(inline_overrides={}),
                event_bus=EventBus(),
                store=store,
                ssh_runner=SshRunner(),
            )
            host.register_provider(prov, enabled=True)
            router = Router()
            ColabModulePlugin(provider=prov, scheduler=sched).register_routes(
                router,
                PluginContext(host, "modules", "colab"),
            )
            bob = _writer_user("writer-bob")
            carol = _writer_user("writer-carol")
            viewer = AuthContext(
                user_id="viewer-dave",
                name="viewer-dave",
                role="viewer",
                strategy="forward-auth",
                authenticated=True,
            )
            admin = _admin_user()
            try:
                # Migrated legacy row preserved under (acct-x, legacy-sess)
                leg_st = sched.get_session_state("legacy-sess", account="acct-x")
                self.assertEqual(leg_st["createdBy"], "writer-bob")
                self.assertEqual(leg_st["account"], "acct-x")

                # 1. P1-9: Colab job logs enforce owner-or-admin check
                _, bob_job = router.dispatch(
                    "POST",
                    "/api/plugins/colab/jobs/submit",
                    body={"mode": "ephemeral", "command": "print('bob-secret-log')", "account": "acct-x"},
                    user=bob,
                )
                bob_jid = bob_job["job"]["jobId"]
                sched.wait_for_job(bob_jid, timeout_s=10.0)

                # Non-owner writer (carol) and viewer (dave) MUST get 403 FORBIDDEN on bob's job logs
                for non_owner in (carol, viewer):
                    with self.assertRaises(RouteError) as err_log:
                        router.dispatch("GET", f"/api/plugins/colab/jobs/{bob_jid}/logs", user=non_owner)
                    self.assertEqual(err_log.exception.status, 403, non_owner.user_id)
                    self.assertEqual(err_log.exception.code, "FORBIDDEN", non_owner.user_id)

                # Owner bob and admin CAN read bob's job logs -> 200
                _, bob_logs = router.dispatch("GET", f"/api/plugins/colab/jobs/{bob_jid}/logs", user=bob)
                self.assertEqual(bob_logs["jobId"], bob_jid)
                _, adm_logs = router.dispatch("GET", f"/api/plugins/colab/jobs/{bob_jid}/logs", user=admin)
                self.assertEqual(adm_logs["jobId"], bob_jid)

                # 2. P1-13: Same session name on two different accounts MUST NOT overwrite ownership or allow cross-account stop!
                _, sx = router.dispatch(
                    "POST",
                    "/api/plugins/colab/sessions",
                    body={"name": "shared-sess", "gpu": "T4", "account": "acct-x"},
                    user=bob,
                )
                self.assertEqual(sx["name"], "shared-sess")
                self.assertEqual(sx["account"], "acct-x")

                _, sy = router.dispatch(
                    "POST",
                    "/api/plugins/colab/sessions",
                    body={"name": "shared-sess", "gpu": "T4", "account": "acct-y"},
                    user=carol,
                )
                self.assertEqual(sy["name"], "shared-sess")
                self.assertEqual(sy["account"], "acct-y")

                # Verify both (acct-x, shared-sess) and (acct-y, shared-sess) keep distinct owners!
                st_x = sched.get_session_state("shared-sess", account="acct-x")
                st_y = sched.get_session_state("shared-sess", account="acct-y")
                self.assertEqual(st_x["createdBy"], "writer-bob")
                self.assertEqual(st_y["createdBy"], "writer-carol")

                # Carol tries to stop Bob's session on acct-x using her identically-named session -> MUST return 403 FORBIDDEN!
                with self.assertRaises(RouteError) as cross_stop_err:
                    router.dispatch(
                        "POST",
                        "/api/plugins/colab/sessions/shared-sess/stop",
                        body={"confirm": True, "account": "acct-x"},
                        user=carol,
                    )
                self.assertEqual(cross_stop_err.exception.status, 403)
                self.assertEqual(cross_stop_err.exception.code, "FORBIDDEN")

                # Bob's session on acct-x is STILL alive and owned by Bob!
                active_x = prov.list_active_sessions_for_account(account="acct-x")
                self.assertTrue(any(s["name"] == "shared-sess" for s in active_x))
                self.assertEqual(sched.get_session_state("shared-sess", account="acct-x")["createdBy"], "writer-bob")

                # Carol CAN stop her own session on acct-y without affecting Bob's session on acct-x
                _, stop_y = router.dispatch(
                    "POST",
                    "/api/plugins/colab/sessions/shared-sess/stop",
                    body={"confirm": True, "account": "acct-y"},
                    user=carol,
                )
                self.assertEqual(stop_y["account"], "acct-y")
                active_x_after = prov.list_active_sessions_for_account(account="acct-x")
                self.assertTrue(any(s["name"] == "shared-sess" for s in active_x_after))
            finally:
                sched.close()
                store.close()


if __name__ == "__main__":
    unittest.main()
