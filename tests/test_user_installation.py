"""User-scoped commands and registration without SSH or a system-wide install."""
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from typer.testing import CliRunner

from rexp.cli.main import app
from rexp.core import machine
from rexp.core.config import init_platform
from rexp.server import environments


class TestUserInstallation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rexp user ")
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        for target, value in (("HOME_DIR", self.home / '.rexp'),
                              ("MACHINE_CONFIG", self.home / '.rexp/config.yaml')):
            patch = mock.patch.object(machine, target, value)
            patch.start()
            self.addCleanup(patch.stop)

    @unittest.skipIf(os.name == 'nt', 'POSIX user launchers and shell profiles')
    def test_root_also_registers_only_in_its_own_home(self):
        with mock.patch.object(Path, 'home', return_value=self.home), \
                mock.patch.object(os, 'geteuid', return_value=0, create=True), \
                mock.patch.dict(os.environ, {'PATH': '/usr/bin:/bin', 'SHELL': '/bin/bash'}):
            result = environments.register_command(sys.executable)
        self.assertEqual(Path(result['path']), self.home / '.local/bin/rexp')
        self.assertTrue(result['new_terminal_required'])
        self.assertIn(str(self.home / '.local/bin'), (self.home / '.profile').read_text())
        self.assertNotIn('/usr/local/bin', (self.home / '.profile').read_text())

    @unittest.skipIf(os.name == 'nt', 'POSIX user symlinks')
    def test_user_symlink_repair_never_rewrites_a_shared_launcher(self):
        shared = self.home / 'shared-rexp'
        original = '#!/old/python\nfrom rexp.cli.main import main\n'
        shared.write_text(original)
        entry = self.home / 'bin/rexp'
        entry.parent.mkdir()
        entry.symlink_to(shared)
        environments.register_command(sys.executable, entry.parent, update_path=False)
        self.assertEqual(shared.read_text(), original)
        self.assertFalse(entry.is_symlink())
        self.assertIn('Managed by rexprun', entry.read_text())

    @unittest.skipIf(os.name == 'nt' or not shutil.which('bash'), 'requires Bash')
    def test_existing_login_profile_and_console_entry_are_repaired_without_activation(self):
        entry = self.home / '.local/bin/rexp'
        entry.parent.mkdir(parents=True)
        entry.write_text('#!/old/python\nfrom rexp.cli.main import main\n')
        profile = self.home / '.bash_profile'
        profile.write_text('# existing login settings\n')
        # Even an inherited PATH containing the directory is not proof that the
        # next SSH login has it. Register its persistent user profile too.
        with mock.patch.object(Path, 'home', return_value=self.home), \
                mock.patch.dict(os.environ, {'PATH': f'{entry.parent}:/usr/bin:/bin', 'SHELL': '/bin/bash'}):
            environments.register_command(sys.executable)
            environments.register_command(sys.executable)
        self.assertEqual(profile.read_text().count('Managed by rexprun'), 1)
        self.assertTrue(profile.read_text().startswith('# existing login settings'))
        self.assertFalse((self.home / '.profile').exists())
        env = {**os.environ, 'HOME': str(self.home), 'PATH': '/usr/bin:/bin',
               'PYTHONPATH': str(Path(__file__).resolve().parents[1])}
        env.pop('PLATFORM_ROOT', None)
        env.pop('VIRTUAL_ENV', None)
        result = subprocess.run([shutil.which('bash'), '--noprofile', '--norc', '-c',
                                 '. "$HOME/.bash_profile"; command -v rexp; rexp version'],
                                cwd=self.home, env=env, capture_output=True, text=True, check=True)
        self.assertIn(str(entry), result.stdout)
        self.assertIn('REXP ', result.stdout)

    @unittest.skipIf(os.name == 'nt', 'POSIX directory modes')
    def test_new_user_config_and_root_are_private_but_existing_modes_are_preserved(self):
        machine.save_machine_config({'platform_root': str(self.home / 'platform')})
        paths = init_platform(self.home / 'platform')
        self.assertEqual(stat.S_IMODE(paths.root.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(machine.HOME_DIR.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(machine.MACHINE_CONFIG.stat().st_mode), 0o600)
        shared = self.home / 'existing'
        shared.mkdir(mode=0o755)
        shared.chmod(0o755)
        init_platform(shared)
        self.assertEqual(stat.S_IMODE(shared.stat().st_mode), 0o755)

    def test_init_persists_runtime_and_entry_for_a_second_management_device(self):
        root = self.home / 'platform'
        entry = self.home / 'bin/rexp'
        def runtime(paths, manager):
            manager.runtime_python = sys.executable
        with mock.patch.dict(os.environ, {'PLATFORM_ROOT': str(root)}), \
                mock.patch.object(environments, 'prepare_runtime', side_effect=runtime), \
                mock.patch.object(environments, 'register_command', return_value={'path': str(entry)}), \
                mock.patch('rexp.server.setup.setup_default_environment', return_value={'python': '/default/python'}):
            result = CliRunner().invoke(app, ['init', '--root', str(root), '--save-default', '--env-manager', 'venv', '--yes'])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn('User command:', result.output)
        config = machine.load_machine_config()
        self.assertEqual(config['platform_root'], str(root.resolve()))
        self.assertEqual(config['runtime_python'], sys.executable)
        self.assertEqual(config['command_entry'], str(entry))
        # The registry is only discovery data, with no control-computer identity.
        self.assertNotIn('server', config)

    def test_selecting_another_storage_root_clears_stale_runtime_registration(self):
        machine.save_machine_config({'platform_root': '/old', 'runtime_python': '/old/python',
                                     'command_entry': '/old/rexp'})
        root = self.home / 'new-root'
        with mock.patch.dict(os.environ, {'PLATFORM_ROOT': str(root)}):
            result = CliRunner().invoke(app, ['init', '--root', str(root), '--save-default', '--skip-default-env', '--yes'])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(machine.load_machine_config()['platform_root'], str(root.resolve()))
        self.assertNotIn('runtime_python', machine.load_machine_config())
        self.assertNotIn('command_entry', machine.load_machine_config())
