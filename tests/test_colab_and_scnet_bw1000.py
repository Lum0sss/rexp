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
import unittest
from urllib.parse import parse_qs, urlsplit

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
from rexp.hub.plugins.modules.colab import (
    ColabConcurrencyError,
    ColabModulePlugin,
    ColabScheduler,
)
from rexp.hub.plugins.providers.colab import (
    ColabGuardError,
    ColabProvider,
)
from rexp.hub.plugins.providers.scnet import (
    BW1000_MIN_PPN,
    SCNetProvider,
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
                body = json.loads(raw) if raw.strip() else None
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
                    body={"account": "main"},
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
                        "idleTimeoutSeconds": 0.18,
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
                recorded["cancel_queries"].append(query)
                return 200, {"code": "0", "data": {"cancelled": query.get("strJobID")}}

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
            self.assertNotIn("GAP_DCU", recorded["submit_bodies"][2]["mapAppJobInfo"])

            # 5. Cancel HPC job
            canceled = prov.cancel_hpc_job("101", "167890", sub_default["jobId"])
            self.assertTrue(canceled["ok"])
            self.assertEqual(recorded["cancel_queries"][0]["strJobManagerID"], "167890")
            self.assertEqual(recorded["cancel_queries"][0]["strJobID"], sub_default["jobId"])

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


if __name__ == "__main__":
    unittest.main()
