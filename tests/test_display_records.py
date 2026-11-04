"""Human times and shared-asset progress must agree with their raw records."""
import copy
import io
import json
import logging
import os
from unittest import mock

from rich.console import Console

from rexp.core.config import load_platform_config, save_platform_config
from rexp.core.paths import Paths
from rexp.core.time_display import display_record, display_timestamp
from rexp.server import assets
from tests.helpers import PlatformTestCase


class TestDisplayRecords(PlatformTestCase):
    def make_asset(self, kind):
        dest = self.root / ('models_store' if kind == 'model' else 'datasets_store') / 'shared'
        dest.mkdir()
        meta = {'kind': kind, 'name': 'shared', 'source': 'modelscope', 'repo_id': 'org/shared',
                'description': '共享模型或数据集', 'status': 'downloading', 'size_bytes': 0,
                'added_at': '2026-11-04T07:49:47+00:00',
                'updated_at': '2026-11-04T07:49:56+00:00',
                'download': {'started_at': '2026-11-04T07:49:47+00:00',
                             'downloaded_bytes': 6321912, 'total_bytes': None},
                'attempts': [{'finished_at': '2026-11-03T23:59:59Z'}]}
        assets._write_manifest(dest, meta)
        return dest

    def test_asset_commands_show_local_times_and_explicit_json_keeps_offsets(self):
        for kind in ('model', 'dataset'):
            with self.subTest(kind=kind):
                dest = self.make_asset(kind)
                before = (dest / assets.MANIFEST).read_bytes()
                human = json.loads(self.run_cli(kind, 'show', 'shared').stdout)
                self.assertEqual(human['added_at'], '2026-11-04 15:49:47')
                self.assertEqual(human['updated_at'], '2026-11-04 15:49:56')
                self.assertEqual(human['download']['started_at'], '2026-11-04 15:49:47')
                self.assertEqual(human['attempts'][0]['finished_at'], '2026-11-04 07:59:59')
                raw = json.loads(self.run_cli(kind, 'show', 'shared', '--json').stdout)
                self.assertEqual(raw['added_at'], '2026-11-04T07:49:47+00:00')
                self.assertEqual(raw['size_bytes'], 6321912)
                self.assertEqual(json.loads(self.run_cli(kind, 'list', '--json').stdout)[0], raw)
                self.assertEqual((dest / assets.MANIFEST).read_bytes(), before)
                with mock.patch.dict(os.environ, {'COLUMNS': '200'}):
                    text = self.run_cli(kind, 'list').stdout
                self.assertIn('6.0 MiB', text)
                self.assertIn('downloaded', text)

    def test_partial_size_uses_existing_progress_without_rescanning_asset_files(self):
        dest = self.make_asset('model')
        with mock.patch.object(assets, '_dir_size', side_effect=AssertionError('listing must not scan')):
            self.assertEqual(assets.list_models(Paths(self.root))[0]['size_bytes'], 6321912)
            self.assertEqual(assets.get_model(Paths(self.root), 'shared')['size_bytes'], 6321912)
        meta = assets._read_manifest(dest)
        meta['status'] = 'failed'
        assets._write_manifest(dest, meta)
        self.assertEqual(assets.get_model(Paths(self.root), 'shared')['size_bytes'], 6321912)

    def test_progress_and_failure_keep_partial_occupancy(self):
        dest = self.make_asset('model')
        (dest / 'partial.bin').write_bytes(b'x' * 8192)
        stop = mock.Mock()
        stop.wait.side_effect = [False, True]
        assets._monitor_progress(dest, stop)
        meta = assets._read_manifest(dest)
        self.assertGreaterEqual(meta['size_bytes'], 8192)
        self.assertEqual(meta['size_bytes'], meta['download']['downloaded_bytes'])
        assets._finalize_download(dest, 'network failed')
        meta = assets._read_manifest(dest)
        self.assertEqual(meta['status'], 'failed')
        self.assertGreaterEqual(meta['size_bytes'], 8192)
        self.assertEqual(meta['size_bytes'], meta['download']['downloaded_bytes'])

    def test_shared_asset_description_update_never_downloads_or_replaces_files(self):
        dest = self.make_asset('model')
        payload = dest / 'weights.bin'
        payload.write_bytes(b'original weights')
        description = 'Dream v0 Instruct 7B 指令模型，供跨项目实验复用。'
        with mock.patch.object(assets, '_download', side_effect=AssertionError('no redownload')):
            result = assets.update_model(Paths(self.root), 'shared', description=description)
        self.assertEqual(result['description'], description)
        self.assertEqual(result['size_bytes'], 6321912)
        self.assertEqual(payload.read_bytes(), b'original weights')
        self.assertEqual(len(assets.list_models(Paths(self.root))), 1)

    def test_timezone_conversion_handles_dst_rollover_and_nested_records(self):
        self.assertEqual(display_timestamp('2026-11-04T23:49:47Z', 'Asia/Shanghai'), '2026-11-05 07:49:47')
        self.assertEqual(display_timestamp('2026-07-04T07:49:47Z', 'America/New_York'), '2026-07-04 03:49:47')
        self.assertEqual(display_timestamp('2026-11-04T07:49:47Z', 'America/New_York'), '2026-11-04 02:49:47')
        self.assertEqual(display_timestamp('2026-11-04T15:49:47+08:00', 'Asia/Shanghai'), '2026-11-04 15:49:47')
        raw = {'saved_at': '2026-11-04T07:49:47Z', 'history': [{'at': '2026-11-04T07:49:47Z'}],
               'description': '2026-11-04T07:49:47Z', 'finished_at': None, 'started_at': 'legacy value'}
        before = copy.deepcopy(raw)
        result = display_record(raw, 'Asia/Shanghai')
        self.assertEqual(result['saved_at'], '2026-11-04 15:49:47')
        self.assertEqual(result['history'][0]['at'], result['saved_at'])
        self.assertEqual(result['description'], raw['description'])
        self.assertIsNone(result['finished_at'])
        self.assertEqual(result['started_at'], 'legacy value')
        self.assertEqual(raw, before)

    def test_environment_report_and_logger_use_platform_timezone_without_suffix(self):
        from rexp.cli import main as cli
        from rexp.server.runner import ExperimentContext
        paths = Paths(self.root)
        cfg = load_platform_config(paths)
        cfg.timezone = 'America/New_York'
        save_platform_config(paths, cfg)
        output = io.StringIO()
        with mock.patch.object(cli, 'console', Console(file=output, width=180)):
            cli._print_environment_report([{'name': 'test', 'detected_at': '2026-11-04T07:49:47Z'}], cfg.timezone)
        self.assertIn('detected: 2026-11-04 02:49:47', output.getvalue())
        context = object.__new__(ExperimentContext)
        context.paths, context.run_id, context.run_dir = paths, 'test-display', self.root / 'test-run'
        (context.run_dir / 'logs').mkdir(parents=True)
        logger = context._make_logger()
        try:
            record = logging.LogRecord(logger.name, logging.INFO, '', 0, 'hello', (), None)
            from datetime import datetime
            record.created = datetime.fromisoformat('2026-11-04T07:49:47+00:00').timestamp()
            for handler in logger.handlers:
                self.assertEqual(handler.format(record), '2026-11-04 02:49:47 INFO hello')
        finally:
            for handler in list(logger.handlers):
                handler.close()
                logger.removeHandler(handler)
