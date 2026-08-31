"""Standalone REXP client CLI (remote control + MCP).

Usage:
    rexp-client config show
    rexp-client config set --url http://host:port | --host H | --port P
    rexp-client ping | info | skills | node | envs | doctor
    rexp-client submit PROJECT VERSION --config PATH
    rexp-client queue | runs [--project P] [--status S] | run RUN_ID
    rexp-client resume|cancel|retry RUN_ID [--config PATH]
    rexp-client eval|analyze RUN_ID [--evaluator NAME|--script NAME]
    rexp-client metrics|analysis RUN_ID
    rexp-client projects | project-create NAME [--version V] [--template T]
    rexp-client upload PROJECT VERSION DIR
    rexp-client mcp
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

from rexp_client.api import PlatformClient
from rexp_client.config import (
    server_url,
    set_server_host,
    set_server_port,
    set_server_url,
)


def _client() -> PlatformClient:
    return PlatformClient(server_url())


def _conn_hint(exc: Exception) -> str:
    name = type(exc).__name__
    msg = str(exc)
    if name == "RemoteDisconnected":
        return "（对端关闭连接：地址可能不是 REXP 服务端，或 UU 映射未生效）"
    if "Connection refused" in msg or name == "ConnectionRefusedError":
        return "（连接被拒：服务端未启动或端口不对）"
    if "timed out" in msg or name in ("TimeoutError", "socket.timeout"):
        return "（连接超时：地址不可达，检查网络/防火墙/UU 映射）"
    return ""


def _out(data) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _upload(project: str, version: str, directory: str) -> dict:
    root = Path(directory).resolve()
    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(root)).replace("\\", "/")
            files[rel] = base64.b64encode(p.read_bytes()).decode("ascii")
    return _client().upload(project, version, files)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rexp-client", description="REXP standalone client")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("config")
    p.add_argument("action", choices=["show", "set"])
    p.add_argument("--url")
    p.add_argument("--host")
    p.add_argument("--port", type=int)

    for name in ("ping", "info", "skills", "node", "envs", "doctor", "queue", "projects", "mcp"):
        sub.add_parser(name)
    sub.choices["ping"].add_argument("--url", help="temporarily test this URL instead of the configured one")

    p = sub.add_parser("submit")
    p.add_argument("project")
    p.add_argument("version")
    p.add_argument("--config", "-c", required=True)

    p = sub.add_parser("runs")
    p.add_argument("--project")
    p.add_argument("--status")

    for name in ("run", "resume", "cancel", "retry", "eval", "analyze", "metrics", "analysis"):
        p = sub.add_parser(name)
        p.add_argument("run_id")
    sub.choices["retry"].add_argument("--config", "-c")
    sub.choices["eval"].add_argument("--evaluator")
    sub.choices["analyze"].add_argument("--script")

    p = sub.add_parser("project-create")
    p.add_argument("project")
    p.add_argument("--version", default="v1")
    p.add_argument("--template", default="default")

    p = sub.add_parser("upload")
    p.add_argument("project")
    p.add_argument("version")
    p.add_argument("directory")

    for kind in ("model", "dataset"):
        p = sub.add_parser(kind)
        p.add_argument("action", choices=["list", "show", "add", "update", "remove"])
        p.add_argument("name", nargs="?")
        p.add_argument("--source", default=None, help="local | modelscope | huggingface (default: modelscope for --repo-id, local for --path)")
        p.add_argument("--repo-id")
        p.add_argument("--path", help="server-local directory to copy in")
        p.add_argument("--description", "-d")
        p.add_argument("--yes", "-y", action="store_true", help="skip confirmation")

    return parser




def _dispatch_asset(args, client) -> None:
    is_model = args.cmd == "model"
    if args.action == "list":
        return _out(client.models() if is_model else client.datasets())
    if args.action == "show":
        if not args.name:
            raise ValueError("name is required for show")
        return _out(client.model(args.name) if is_model else client.dataset(args.name))
    if args.action == "add":
        if not args.name:
            raise ValueError("name is required for add")
        try:
            return _out(
                client.add_model(args.name, source=args.source, repo_id=args.repo_id, path=args.path, description=args.description)
                if is_model
                else client.add_dataset(args.name, source=args.source, repo_id=args.repo_id, path=args.path, description=args.description)
            )
        except Exception as exc:
            print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
            print(
                f"提示：add 超时不代表失败——服务端可能已开始下载。用 '{args.cmd} show {args.name}' 查看状态。",
                file=sys.stderr,
            )
            return 1
    if args.action == "update":
        if not args.name:
            raise ValueError("name is required for update")
        return _out(
            client.update_model(args.name, description=args.description, source=args.source, repo_id=args.repo_id)
            if is_model
            else client.update_dataset(args.name, description=args.description, source=args.source, repo_id=args.repo_id)
        )
    if args.action == "remove":
        if not args.name:
            raise ValueError("name is required for remove")
        if not args.yes:
            print(f"Removing {args.cmd} '{args.name}'... (--yes to skip)", file=sys.stderr)
        return _out(client.remove_model(args.name) if is_model else client.remove_dataset(args.name))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "config":
            if args.action == "show":
                print(f"Server URL: {server_url()}")
            elif args.url:
                print(f"Server URL set to {set_server_url(args.url)}")
            elif args.host:
                print(f"Server URL set to {set_server_host(args.host)}")
            elif args.port is not None:
                print(f"Server URL set to {set_server_port(args.port)}")
            else:
                print("Provide --url, --host or --port", file=sys.stderr)
                return 1
        elif args.cmd == "ping":
            url = args.url or server_url()
            try:
                info = PlatformClient(url).health()
                print(f"OK {url} status={info.get('status')}")
            except Exception as exc:
                print(f"Error: {type(exc).__name__}: {exc} {_conn_hint(exc)}", file=sys.stderr)
                return 1
        elif args.cmd == "info":
            _out(_client().platform_info())
        elif args.cmd == "skills":
            _out(_client().skills())
        elif args.cmd == "node":
            _out(_client().node_info())
        elif args.cmd == "envs":
            _out(_client().envs())
        elif args.cmd == "doctor":
            _out(_client().doctor())
        elif args.cmd == "submit":
            _out(_client().submit(args.project, args.version, args.config))
        elif args.cmd == "queue":
            _out(_client().queue())
        elif args.cmd == "runs":
            _out(_client().list_runs(project=args.project, status=args.status))
        elif args.cmd == "run":
            _out(_client().get_run(args.run_id))
        elif args.cmd == "resume":
            _out(_client().resume(args.run_id))
        elif args.cmd == "cancel":
            _out(_client().cancel(args.run_id))
        elif args.cmd == "retry":
            _out(_client().retry(args.run_id, args.config))
        elif args.cmd == "eval":
            _out(_client().eval(args.run_id, args.evaluator))
        elif args.cmd == "analyze":
            _out(_client().analyze(args.run_id, args.script))
        elif args.cmd == "metrics":
            _out(_client().run_metrics(args.run_id))
        elif args.cmd == "analysis":
            _out(_client().run_analysis(args.run_id))
        elif args.cmd == "projects":
            _out(_client().projects())
        elif args.cmd == "project-create":
            _out(_client().create_project(args.project, args.version, args.template))
        elif args.cmd == "upload":
            _out(_upload(args.project, args.version, args.directory))
        elif args.cmd in ("model", "dataset"):
            return _dispatch_asset(args, _client())
        elif args.cmd == "mcp":
            from rexp_client.mcp import _run

            _run()
        else:
            build_parser().print_help()
            return 1
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
