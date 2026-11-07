"""Boot lifecycle is opt-in, scoped to a root and independent of experiment pauses."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from unittest import mock

from rexp.core.paths import Paths
from rexp.server import autostart
from tests.helpers import PlatformTestCase


class TestAutostart(PlatformTestCase):
    def setUp(self):
        super().setUp()
        self.paths = Paths(self.root)
        self.unit = self.root.parent / 'systemd/user/test.service'
        self.calls = []
        self.enabled = False
        self.active = False
        def ctl(*args, **kwargs):
            self.calls.append(args)
            if args[0] == 'enable': self.enabled = True
            if args[0] == 'disable': self.enabled = False
            if args[0] == 'start': self.active = True
            if args[0] == 'stop': self.active = False
            out = 'enabled' if self.enabled else 'disabled'
            rc = 0 if args[0] != 'is-active' or self.active else 3
            return subprocess.CompletedProcess(args, rc, out, '')
        for name, value in [('_supported', True), ('_system', False), ('_unit_path', self.unit), ('_linger', True)]:
            patcher = mock.patch.object(autostart, name, return_value=value)
            patcher.start(); self.addCleanup(patcher.stop)
        patcher = mock.patch.object(autostart, '_ctl', side_effect=ctl)
        patcher.start(); self.addCleanup(patcher.stop)

    def test_opt_in_starts_idle_scheduler_and_disable_leaves_running(self):
        self.assertFalse(autostart.status(self.paths)['installed'])
        result = autostart.configure(self.paths, True)
        self.assertTrue(result['enabled']); self.assertTrue(result['boot_ready']); self.assertTrue(result['active'])
        unit = self.unit.read_text()
        self.assertIn('WantedBy=default.target', unit)
        self.assertIn('--foreground', unit); self.assertIn('--resume-interrupted', unit)
        self.assertIn('KillMode=mixed', unit)
        self.assertIn(f'PLATFORM_ROOT={self.paths.root}', unit)
        self.assertIn(str(self.paths.internal_dir() / 'scheduler.log'), unit)
        self.assertIn(str(Path(sys.executable).absolute()), unit)
        result = autostart.configure(self.paths, False)
        self.assertFalse(result['enabled']); self.assertTrue(result['active'])
        self.assertNotIn(('stop', autostart._name(self.paths)), self.calls)
        # Disabling boot startup still permits manually starting and stopping the service.
        self.assertTrue(autostart.stop_managed(self.paths)); self.assertFalse(self.active)
        self.assertTrue(autostart.start_managed(self.paths)); self.assertTrue(self.active)

    def test_enable_reuses_existing_foreground_scheduler(self):
        with mock.patch('rexp.server.services.scheduler_info', return_value={'alive':True}):
            result = autostart.configure(self.paths, True)
        self.assertTrue(result['enabled'])
        self.assertFalse(result['active'])
        self.assertNotIn(('start',autostart._name(self.paths)), self.calls)

    def test_permission_failure_does_not_register_false_boot_success(self):
        with mock.patch.object(autostart, '_linger', return_value=False), mock.patch.object(autostart, '_run', side_effect=RuntimeError('permission denied')):
            with self.assertRaisesRegex(RuntimeError, 'enable-linger'):
                autostart.configure(self.paths, True)
        self.assertFalse(self.unit.exists())

    def test_unmanaged_units_are_not_overwritten(self):
        self.unit.parent.mkdir(parents=True)
        self.unit.write_text('[Service]\nExecStart=/bin/true\n')
        with self.assertRaisesRegex(RuntimeError, 'unmanaged'):
            autostart.configure(self.paths, True)
        self.assertIn('/bin/true', self.unit.read_text())
        self.assertFalse(autostart.start_managed(self.paths))

    def test_non_systemd_hosts_have_an_explicit_unsupported_state(self):
        with mock.patch.object(autostart, '_supported', return_value=False):
            info=autostart.status(self.paths)
            self.assertFalse(info['supported'])
            self.assertFalse(autostart.start_managed(self.paths))
            with self.assertRaisesRegex(RuntimeError, 'Linux'):
                autostart.configure(self.paths, True)
        self.assertFalse(self.unit.exists())

    def test_unit_paths_keep_literal_dollars_percent_and_spaces(self):
        self.paths=Paths(self.root.parent / 'a space %h $name')
        self.paths.ensure()
        from rexp.core.config import init_platform
        init_platform(self.paths.root)
        unit=autostart.unit_text(self.paths)
        self.assertIn('a space %%h $name',unit)
        self.assertIn('Restart=on-failure',unit)
        self.assertNotEqual(autostart._name(self.paths),autostart._name(Paths(self.root)))

    def test_sigterm_waits_for_checkpoint_and_keeps_resume_intent(self):
        self.create_project()
        config=self.write_config(**{'experiment.generation.total_samples':5000,'experiment.generation.sleep_seconds':0.02})
        run_id=self.submit(config_path=config)
        env={**os.environ,'PLATFORM_ROOT':str(self.root),'REXP_HOME':str(self.root.parent/'user-config')}
        proc=subprocess.Popen([sys.executable,'-m','rexp','start','--foreground','--resume-interrupted'],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
        try:
            deadline=time.monotonic()+20
            while time.monotonic()<deadline:
                store=self.store();run=store.get_run(run_id);store.close()
                if run['status']=='RUNNING' and (run.get('progress') or 0)>=2: break
                if proc.poll() is not None: self.fail(proc.stderr.read())
                time.sleep(.1)
            else: self.fail('test run did not start')
            proc.send_signal(signal.SIGTERM)
            _,err=proc.communicate(timeout=25)
            self.assertEqual(proc.returncode,0,err)
            store=self.store()
            try:
                run=store.get_run(run_id)
                self.assertEqual(run['status'],'PAUSED')
                self.assertEqual(run['resume_on_start'],1)
                self.assertIsNotNone(run['checkpoint_meta'])
                self.assertEqual(store.get_platform_status()['status'],'OFF')
            finally: store.close()
        finally:
            if proc.poll() is None: proc.kill();proc.wait()
