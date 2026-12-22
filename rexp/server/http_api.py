"""Authenticated node HTTP control plane; this service never schedules for other nodes."""
from __future__ import annotations
import json
import signal
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs, unquote

from rexp.core.config import load_platform_config
from rexp.core.state_store import StateStore, now_iso
from rexp.server import services, lab, lab_queue, tune_queries, tuning
from rexp.server.resource_snapshot import resource_snapshot
from rexp.version import __version__


class ApiError(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message


class NodeApi:
    def __init__(self, paths, *, scheduler_controller=None):
        self.paths = paths
        self.cache = {}
        self.cache_lock = threading.Lock()
        self.scheduler_controller = scheduler_controller

    def cached(self, key, seconds, load):
        with self.cache_lock:
            current = self.cache.get(key)
            if current and current[0] > time.monotonic():
                return current[1]
            result = load()
            self.cache[key] = (time.monotonic() + seconds, result)
            return result

    def dispatch(self, method, pathname, query, body):
        paths = self.paths
        def number(name, default):
            try:
                return int(query.get(name, str(default)))
            except (ValueError, TypeError) as exc:
                raise ValueError(f'Invalid {name}') from exc
        is_cloud = lab.is_cloud_container(paths)
        owner = {}
        if 'owner_uid' in query or 'owner_name' in query:
            name = query.get('owner_name')
            if is_cloud:
                if not name:
                    raise ValueError('owner_name is required')
                if method != 'GET':
                    raise ApiError(403, 'Scoped requests cannot change node state')
                owner = {'owner_name': name}
            else:
                uid = number('owner_uid', -1)
                if uid < 0 or not name:
                    raise ValueError('Both owner_uid and owner_name are required')
                if method != 'GET':
                    raise ApiError(403, 'Scoped requests cannot change node state')
                owner = {'owner_uid': uid, 'owner_name': name}

        def own(run_id):
            run = lab.owned_run(paths, run_id)
            if owner and any(run.get(key) != value for key, value in owner.items()):
                raise ApiError(403, 'Only your own experiments are accessible')

        def scoped(row):
            return lab.member_run(row) if owner else row

        if pathname == '/api/v1/info' and method == 'GET':
            data = lab.settings(paths)
            caps = ['runs-page','tune-page','run-management','priority','system-accounts','owner-scoped-reads','dispatch-queue','priority-plan','external-occupancy','gpu-model-scheduling','embedded-scheduler','storage-roots','assets-readonly','remote-submit','environment-summary','run-results','remote-evaluate-analyze','shared-environments','member-workspaces']
            if data.get('cloud_container'):
                caps.append('cloud-container')
            return {'api_version': 1, 'platform_version': __version__,
                    'node_instance_id': data['node_instance_id'], 'platform_root': str(paths.root),
                    'node_id': load_platform_config(paths).node_id, 'multi_user': data['multi_user'],
                    'cloud_container': bool(data.get('cloud_container')),
                    'scheduler_authority': 'node',
                    'daemon_mode': 'single-daemon' if self.scheduler_controller is not None else 'api-only',
                    'storage': lab.storage_info(paths),
                    'environments': lab.environments_summary(paths),
                    'capabilities': caps}
        if pathname == '/api/v1/status' and method == 'GET':
            summary = self.cached('status', 3, lambda: services.status_summary(paths))
            sched_merged = {**(summary.get('scheduler') or {}), **lab.scheduler_autostart_info(paths)}
            summary = {**summary, 'scheduler': sched_merged}
            if not owner:
                return summary
            store = StateStore(paths)
            try:
                return {**summary, 'runs_by_status': store.run_counts(**owner)}
            finally:
                store.close()
        if pathname == '/api/v1/resources' and method == 'GET':
            node_hw = self.cached('node_hw', 60, lambda: services.node_info(paths) or None)
            snap = self.cached('resources', 2, lambda: resource_snapshot(node=node_hw))
            storage = self.cached('disk_usage', 15, lambda: lab.storage_info(paths, include_user_usage=True))
            return {**snap, 'storage': storage}
        if pathname == '/api/v1/assets' and method == 'GET':
            return {
                'models': services.list_models(paths),
                'datasets': services.list_datasets(paths),
                'storage': lab.storage_info(paths),
            }
        if pathname == '/api/v1/submit' and method == 'POST':
            import os
            import pwd
            import re
            name = body.get('owner_name')
            if is_cloud:
                if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', name):
                    raise ValueError('Valid owner_name is required for cloud container submit')
                return lab.submit_sources(paths, os.getuid(), body, logical_owner=name)
            uid = body.get('owner_uid')
            if type(uid) is not int or uid < 0 or not isinstance(name, str) or not name:
                raise ValueError('Both owner_uid and owner_name are required for remote submit')
            try:
                user = pwd.getpwuid(uid)
            except KeyError as exc:
                raise ValueError('System account UID does not exist on this node') from exc
            if user.pw_name != name:
                raise ApiError(403, 'Submitted owner_uid and owner_name do not match this node')
            return lab.submit_sources(paths, uid, body)
        if pathname == '/api/v1/accounts/resolve' and method == 'GET':
            import os
            import re
            uname = query.get('username', '')
            if is_cloud:
                if not re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', uname):
                    raise ValueError('Invalid username format')
                return {'username': uname, 'uid': os.getuid(), 'gid': os.getgid(), 'cloud_container': True}
            return lab.account(uname)
        if pathname in ('/api/v1/runs', '/api/v1/queue') and method == 'GET':
            store = StateStore(paths)
            paging = {'page': number('page', 1), 'page_size': number('page_size', 30), **owner}
            try:
                if pathname.endswith('/queue'):
                    return lab_queue.queue_page(store, **paging)
                result = store.run_page(**paging, search=query.get('search', ''), status=query.get('status', 'all'),
                                        kind=query.get('kind', 'all'))
                return {**result, 'runs': [scoped(run) for run in result['runs']]}
            finally:
                store.close()
        if pathname == '/api/v1/tune' and method == 'GET':
            return tuning.search_list(paths, **owner)
        if pathname == '/api/v1/scheduler':
            if method == 'GET':
                info = {**services.scheduler_info(paths), **lab.scheduler_autostart_info(paths)}
                if self.scheduler_controller is not None:
                    info = {**info, 'embedded': self.scheduler_controller.is_running()}
                return info
            if method == 'POST':
                res = lab.manage_scheduler(paths, body, controller=self.scheduler_controller)
                with self.cache_lock:
                    self.cache.pop('status', None)
                return res
        parts = pathname.strip('/').split('/')
        if len(parts) >= 4 and parts[:3] == ['api','v1','runs']:
            run_id = parts[3]
            if not __import__('re').fullmatch(r'run_\d+', run_id):
                raise ValueError('Invalid run ID')
            own(run_id)
            if len(parts) == 4 and method == 'GET':
                return scoped(services.get_run(paths, run_id))
            if len(parts) == 5 and method == 'GET':
                if parts[4] == 'priority-plan':
                    if owner:
                        raise ApiError(403, 'Priority plans are for Web administrators')
                    return lab_queue.priority_run(paths, run_id)
                if parts[4] == 'storage':
                    return services.clean_run(paths, run_id, confirm=False)
                if parts[4] == 'logs':
                    return services.run_logs(paths, run_id, number('lines', 100))
                if parts[4] == 'results':
                    return services.run_results(paths, run_id)
                if parts[4] == 'file':
                    return services.run_read_file(paths, run_id, query.get('path', ''), max_bytes=number('max_bytes', 262144))
            if len(parts) == 6 and parts[4] == 'actions' and method == 'POST':
                if parts[5] == 'expedite':
                    confirmation = body.get('confirmation')
                    if not isinstance(confirmation, dict):
                        raise ValueError('Confirm a priority plan first')
                    return lab_queue.priority_run(paths, run_id, confirmation)
                if parts[5] == 'evaluate':
                    return services.eval_run(paths, run_id, body.get('script'))
                if parts[5] == 'analyze':
                    return services.analyze_run(paths, run_id, body.get('script'))
                return lab.manage_run(paths, run_id, parts[5], body)
        if len(parts) >= 4 and parts[:3] == ['api','v1','tune']:
            run_id = parts[3]
            own(run_id)
            if len(parts) == 4 and method == 'GET':
                return scoped(tune_queries.summary(paths, run_id))
            if len(parts) == 5:
                if parts[4] == 'trials' and method == 'GET':
                    result = tune_queries.trial_page(paths, run_id, page=number('page',1), page_size=number('page_size',30),
                        sort=query.get('sort','default'), status=query.get('status','all'), query=query.get('query',''),
                        active=query.get('active','0') == '1')
                    if owner:
                        result['trials'] = [scoped(trial) for trial in result['trials']]
                    return result
                if parts[4] == 'charts' and method == 'GET':
                    return tune_queries.analytics(paths, run_id, query.get('metric',''))
                if parts[4] == 'policy' and method == 'POST':
                    if type(body.get('yield_to_normal')) is not bool:
                        raise ValueError('yield_to_normal must be boolean')
                    return tuning.set_search_policy(paths, run_id, body['yield_to_normal'])
            if len(parts) == 6 and parts[4] == 'trial' and method == 'GET':
                result = tune_queries.trial_detail(paths, run_id, parts[5])
                if owner:
                    result['trial'] = scoped(result['trial'])
                return result
        raise ApiError(404, 'Endpoint not found')


def make_server(paths, host='127.0.0.1', port=8787, *, scheduler_controller=None):
    if not lab.settings(paths):
        raise ValueError('Run rexp api init before starting the node API')
    app = NodeApi(paths, scheduler_controller=scheduler_controller)
    class Handler(BaseHTTPRequestHandler):
        server_version = 'REXP-Node/1'
        def log_message(self, *_):
            pass  # Never log bearer tokens or request bodies.
        def respond(self, code, value):
            data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(data)))
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('X-REXP-Node',lab.settings(paths)['node_instance_id'])
            self.end_headers()
            self.wfile.write(data)
        def handle_request(self):
            self.connection.settimeout(30)
            auth = self.headers.get('Authorization','')
            if not auth.startswith('Bearer ') or not lab.authenticate(paths, auth[7:]):
                return self.respond(401, {'error':'Invalid node credential'})
            try:
                parsed = urlsplit(self.path)
                values = parse_qs(parsed.query, keep_blank_values=True)
                if any(len(v) != 1 for v in values.values()):
                    raise ValueError('Duplicate query parameters')
                body = {}
                if self.command == 'POST':
                    size = int(self.headers.get('Content-Length','0'))
                    max_size = 80 * 1024 * 1024 if unquote(parsed.path) == '/api/v1/submit' else 32768
                    if self.headers.get('Transfer-Encoding') or not 0 <= size <= max_size:
                        raise ValueError('Invalid request size')
                    body = json.loads(self.rfile.read(size) or b'{}')
                    if not isinstance(body, dict):
                        raise ValueError('Request must be an object')
                value = app.dispatch(self.command, unquote(parsed.path), {k:v[0] for k,v in values.items()}, body)
                if self.command == 'POST':
                    with (paths.internal_dir() / 'api-audit.jsonl').open('a',encoding='utf-8') as stream:
                        stream.write(json.dumps({'at':now_iso(),'path':parsed.path,'actor':self.headers.get('X-REXP-Actor','central-web')[:100]})+'\n')
                self.respond(200, value)
            except ApiError as exc:
                self.respond(exc.status, {'error':exc.message})
            except PermissionError:
                self.respond(403, {'error':'Operation not permitted'})
            except FileNotFoundError:
                self.respond(404, {'error':'Run or resource not found'})
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                self.respond(400, {'error':str(exc)})
            except Exception:
                self.respond(500, {'error':'Node operation failed; inspect the node service log'})
        do_GET = handle_request
        do_POST = handle_request
    return ThreadingHTTPServer((host,port),Handler)


def serve(paths, host, port, *, cert=None, key=None, allow_http=False, start_scheduler=False):
    if host not in ('localhost','127.0.0.1','::1') and not cert and not allow_http:
        raise ValueError('Non-loopback binding requires TLS or --allow-http for an explicitly trusted private network')
    if bool(cert) != bool(key):
        raise ValueError('Provide both --tls-cert and --tls-key')
    controller = lab.EmbeddedSchedulerController(paths)
    server = make_server(paths, host, port, scheduler_controller=controller)
    if cert:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert,key)
        server.socket = context.wrap_socket(server.socket, server_side=True)
    broker = lab.start_broker(paths)
    lab.cleanup_tmp_dir(paths)
    _stop_tmp_gc = threading.Event()
    def _tmp_gc_loop():
        while not _stop_tmp_gc.wait(6 * 3600):
            try:
                lab.cleanup_tmp_dir(paths)
            except Exception:
                pass
    threading.Thread(target=_tmp_gc_loop, daemon=True).start()
    if start_scheduler and not lab.scheduler_autostart_info(paths)['auto_start']:
        try:
            lab.set_scheduler_autostart(paths, True, sync_systemd=False)
        except Exception:
            pass
    if start_scheduler or lab.scheduler_autostart_info(paths)['auto_start']:
        controller.start()
    if threading.current_thread() is threading.main_thread() and hasattr(signal, 'SIGTERM'):
        def _handle_term(*_):
            threading.Thread(target=server.shutdown, daemon=True).start()
        signal.signal(signal.SIGTERM, _handle_term)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _stop_tmp_gc.set()
        controller.shutdown()
        server.server_close()
        broker.shutdown(); broker.server_close()
        __import__('pathlib').Path(lab.settings(paths)['socket']).unlink(missing_ok=True)
