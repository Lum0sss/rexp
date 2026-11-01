"""Manager selection, isolated runtime bootstrap and reusable per-root environments."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from typer.testing import CliRunner

from rexp.cli.main import app
from rexp.core.config import init_platform, load_nodes_config, save_nodes_config
from rexp.core.schemas import EnvironmentManager, NodeEnvironment
from rexp.server import environments as env
from rexp.server.setup import setup_default_environment


class TestEnvironmentSetup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        home = Path(self.tmp.name) / 'user-config'
        for name, value in (('HOME_DIR', home), ('MACHINE_CONFIG', home / 'config.yaml')):
            patcher = mock.patch('rexp.core.machine.' + name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(env, "register_command", return_value={"path": "/test/bin/rexp"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.paths = init_platform(Path(self.tmp.name) / 'root')

    def bind(self, kind='venv', executable=None):
        node = load_nodes_config(self.paths)
        node.environment_manager = EnvironmentManager(kind=kind, executable=executable, runtime_python=sys.executable)
        save_nodes_config(self.paths, node)
        return node.environment_manager

    def test_automatic_preference_and_explicit_selection(self):
        available = {'uv': '/uv', 'conda': '/conda'}
        self.assertEqual(env.select_manager(available).kind, 'uv')
        self.assertEqual(env.select_manager({'uv': None, 'conda': '/conda'}).kind, 'conda')
        self.assertEqual(env.select_manager({}).kind, 'venv')
        self.assertEqual(env.select_manager(available, 'conda').kind, 'conda')
        self.assertEqual(env.select_manager(available, 'venv').kind, 'venv')
        with self.assertRaisesRegex(ValueError, 'not installed'):
            env.select_manager({}, 'uv')
        with self.assertRaises(ValueError):
            env.select_manager({}, 'invalid')

    def test_install_network_limits_preserve_offline_and_user_settings(self):
        with mock.patch.dict(os.environ, {'UV_OFFLINE': 'true', 'UV_FIND_LINKS': '/wheels',
                'PIP_NO_INDEX': '1', 'PIP_FIND_LINKS': '/wheels', 'UV_HTTP_TIMEOUT': '45'}, clear=True), \
                mock.patch.object(env.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, 'ready', '')) as run:
            self.assertEqual(env.run(['/uv', 'pip', 'install']), 'ready')
        inherited = run.call_args.kwargs['env']
        self.assertEqual(inherited['UV_HTTP_TIMEOUT'], '45')
        self.assertEqual(inherited['UV_HTTP_RETRIES'], '1')
        self.assertEqual(inherited['PIP_DEFAULT_TIMEOUT'], '15')
        self.assertEqual(inherited['PIP_RETRIES'], '1')
        for key in ('UV_OFFLINE', 'UV_FIND_LINKS', 'PIP_NO_INDEX', 'PIP_FIND_LINKS'):
            self.assertIn(key, inherited)

    def test_environment_timeout_has_repair_guidance(self):
        with mock.patch.object(env.subprocess, 'run', side_effect=subprocess.TimeoutExpired(['uv'], 10)):
            with self.assertRaisesRegex(RuntimeError, 'UV_OFFLINE=true'):
                env.run(['/uv', 'venv'], timeout=10)

    def test_existing_binding_is_stable(self):
        manager = self.bind()
        self.assertEqual(env.select_manager({'uv': '/uv'}, existing=manager), manager)
        switched = env.select_manager({'uv': '/uv'}, 'uv', existing=manager)
        self.assertEqual(switched.kind, 'uv')
        self.assertEqual(switched.runtime_python, manager.runtime_python)
        broken = EnvironmentManager(kind='uv', executable='/nonexistent/uv')
        with self.assertRaisesRegex(ValueError, 'missing'):
            env.select_manager({}, existing=broken)

    def test_uv_creation_and_pip_target_are_isolated(self):
        manager = self.bind('uv', '/uv')
        python = env.python_in(self.paths.root / 'env/default', 'uv')
        with mock.patch.object(env, 'run', return_value='ready') as run:
            result = setup_default_environment(self.paths)
        self.assertEqual(result['python'], str(python))
        self.assertEqual(run.call_args_list[0].args[0], ['/uv', 'venv', '--seed', '--python', sys.executable, self.paths.root / 'env/default'])
        self.assertEqual(run.call_args_list[1].args[0][:5], ['/uv', 'pip', 'install', '--python', python])
        self.assertNotIn('torch', str(run.call_args_list))
        registered = load_nodes_config(self.paths).environments['default']
        self.assertEqual(registered.manager, 'uv')

    def test_conda_creation_uses_root_env_and_requested_version(self):
        self.bind('conda', '/conda')
        with mock.patch.object(env, 'run', return_value='ready') as run:
            env.create_environment(self.paths, 'baseline', '测试基线环境', '3.11')
        command = run.call_args_list[0].args[0]
        self.assertIn('--prefix', command)
        self.assertIn(self.paths.root / 'env/baseline', command)
        self.assertIn('python=3.11', command)
        self.assertNotIn('--name', command)

    def test_failed_dependency_install_is_not_registered_and_can_retry(self):
        self.bind()
        python = env.python_in(self.paths.root / 'env/default', 'venv')
        python.parent.mkdir(parents=True)
        python.touch()
        (python.parent.parent / 'pyvenv.cfg').touch()
        with mock.patch.object(env, 'run', side_effect=RuntimeError('network failed')):
            with self.assertRaisesRegex(RuntimeError, 'network failed'):
                setup_default_environment(self.paths)
        self.assertNotIn('default', load_nodes_config(self.paths).environments)
        with mock.patch.object(env, 'run', return_value='ready'):
            self.assertTrue(setup_default_environment(self.paths)['registered'])
        self.assertTrue(self.paths.platform_config().exists())

    def test_existing_default_preserved_without_installation(self):
        self.bind()
        node = load_nodes_config(self.paths)
        node.environments['default'] = NodeEnvironment(name='default', python=sys.executable, description='保留介绍')
        save_nodes_config(self.paths, node)
        with mock.patch.object(env, 'run') as run:
            result = setup_default_environment(self.paths)
        self.assertFalse(result['registered'])
        run.assert_not_called()
        self.assertEqual(load_nodes_config(self.paths).environments['default'].description, '保留介绍')

    def test_broken_registered_default_is_reported(self):
        self.bind()
        node = load_nodes_config(self.paths)
        node.environments['default'] = NodeEnvironment(name='default', python='/missing/python')
        save_nodes_config(self.paths, node)
        with self.assertRaisesRegex(RuntimeError, 'interpreter is missing'):
            setup_default_environment(self.paths)

    def test_names_cannot_escape_root_or_replace_runtime(self):
        self.bind()
        for name in ('../outside', 'a/b', 'a\\b', 'platform', 'base', ''):
            with self.subTest(name=name), self.assertRaises(ValueError):
                env.create_environment(self.paths, name, 'purpose')
        with self.assertRaisesRegex(ValueError, 'blank'):
            env.create_environment(self.paths, 'valid', ' ')

    def test_registered_environment_is_never_overwritten(self):
        self.bind()
        with mock.patch.object(env, 'run', return_value='ready'):
            env.create_environment(self.paths, 'reuse', 'original')
        with mock.patch.object(env, 'run') as run, self.assertRaisesRegex(ValueError, 'already registered'):
            env.create_environment(self.paths, 'reuse', 'replacement')
        run.assert_not_called()

    def test_real_venv_has_distinct_prefix_and_no_system_site_packages(self):
        manager = self.bind()
        python, created = env.create_interpreter(self.paths, manager, 'actual')
        self.assertTrue(created)
        result = subprocess.run([str(python), '-c', 'import sys,json;print(json.dumps([sys.prefix,sys.base_prefix]))'], check=True, capture_output=True, text=True)
        prefix, base = json.loads(result.stdout)
        self.assertNotEqual(prefix, base)
        self.assertEqual(Path(prefix), self.paths.root / 'env/actual')
        config = (Path(prefix) / 'pyvenv.cfg').read_text().lower()
        self.assertIn('include-system-site-packages = false', config)
        self.assertFalse(env.create_interpreter(self.paths, manager, 'actual')[1])

    def test_system_runtime_bootstraps_and_installs_platform(self):
        manager = EnvironmentManager(kind='uv', executable='/uv')
        python = env.python_in(self.paths.root / 'env/platform', 'uv')
        with mock.patch.object(sys, 'prefix', sys.base_prefix), mock.patch.object(env, 'create_interpreter', return_value=(python, True)) as create, mock.patch.object(env, 'install_packages') as install, mock.patch.object(env, 'run'):
            self.assertEqual(env.prepare_runtime(self.paths, manager), str(python))
        create.assert_called_once_with(self.paths, manager, 'platform', analysis=False)
        self.assertEqual(install.call_args.args[1], python)
        self.assertNotIn('torch', str(install.call_args))

    def test_isolated_runtime_reused_without_package_download(self):
        manager = self.bind()
        with mock.patch.object(env, 'install_packages') as install:
            self.assertEqual(env.prepare_runtime(self.paths, manager), sys.executable)
        install.assert_not_called()

    def test_uv_install_is_contained_and_requires_explicit_caller(self):
        executable = env.python_in(self.paths.internal_dir() / 'bootstrap', 'venv').parent / ('uv.exe' if os.name == 'nt' else 'uv')
        executable.parent.mkdir(parents=True)
        executable.touch()
        with mock.patch.object(env, 'run', return_value='') as run:
            self.assertEqual(env.install_manager(self.paths, 'uv'), str(executable))
        self.assertIn('uv', run.call_args.args[0])
        self.assertIn(str(self.paths.internal_dir() / 'bootstrap'), str(run.call_args_list))

    def test_yes_without_managers_never_installs_a_manager(self):
        with mock.patch.object(env, 'available_managers', return_value={}), mock.patch.object(env, 'install_manager') as install, mock.patch.object(env, 'prepare_runtime', side_effect=lambda p,m: setattr(m, 'runtime_python', sys.executable)), mock.patch.object(env, 'run', return_value='ready'), mock.patch.dict(os.environ, {'PLATFORM_ROOT': str(self.paths.root), 'REXP_HOME': self.tmp.name}):
            result = CliRunner().invoke(app, ['init', '--root', str(self.paths.root), '--yes'])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(load_nodes_config(self.paths).environment_manager.kind, 'venv')
        install.assert_not_called()

    def test_explicit_install_and_create_cli(self):
        with mock.patch.object(env, 'available_managers', return_value={}), mock.patch.object(env, 'install_manager', return_value='/private/uv') as install, mock.patch.object(env, 'prepare_runtime', side_effect=lambda p,m: setattr(m, 'runtime_python', sys.executable)), mock.patch.object(env, 'run', return_value='ready'), mock.patch.dict(os.environ, {'PLATFORM_ROOT': str(self.paths.root)}):
            result = CliRunner().invoke(app, ['init', '--root', str(self.paths.root), '--install-manager', 'uv', '--yes'])
            self.assertEqual(result.exit_code, 0, result.output)
            created = CliRunner().invoke(app, ['node', 'env', 'create', 'baseline', '--python', '3.11', '--description', '基线环境'])
        self.assertEqual(created.exit_code, 0, created.output)
        self.assertEqual(install.call_args.args[0].root, self.paths.root)
        self.assertEqual(install.call_args.args[1], 'uv')
        self.assertEqual(load_nodes_config(self.paths).environments['baseline'].manager, 'uv')

    def test_runtime_forwarding_respects_root_and_prevents_recursion(self):
        python = env.python_in(self.paths.root / 'env/platform', 'venv')
        python.parent.mkdir(parents=True)
        python.touch()
        node = load_nodes_config(self.paths)
        node.environment_manager = EnvironmentManager(kind='venv', runtime_python=str(python))
        save_nodes_config(self.paths, node)
        with mock.patch.dict(os.environ, {'PLATFORM_ROOT': str(self.paths.root), 'REXP_RUNTIME_FORWARDED': ''}):
            self.assertIsNone(env.configured_runtime(['init']))
            self.assertEqual(env.configured_runtime(['status']), str(python))
            self.assertIsNone(env.configured_runtime(['status']))
        with mock.patch.dict(os.environ, {'PLATFORM_ROOT': str(Path(self.tmp.name) / 'other'), 'REXP_RUNTIME_FORWARDED': ''}):
            self.assertIsNone(env.configured_runtime(['status']))


    def test_interactive_decline_uses_venv_without_installation(self):
        def detected():
            sys.stdin.isatty = lambda: True
            return {}
        with mock.patch.object(env, 'available_managers', side_effect=detected), mock.patch('rexp.cli.main.typer.prompt', return_value='no') as prompt, mock.patch.object(env, 'install_manager') as install, mock.patch.object(env, 'prepare_runtime', side_effect=lambda p,m: setattr(m, 'runtime_python', sys.executable)), mock.patch.object(env, 'run', return_value='ready'), mock.patch.dict(os.environ, {'PLATFORM_ROOT':str(self.paths.root)}):
            result = CliRunner().invoke(app, ['init', '--root', str(self.paths.root)])
        self.assertEqual(result.exit_code, 0, result.output)
        prompt.assert_called_once()
        install.assert_not_called()
        self.assertEqual(load_nodes_config(self.paths).environment_manager.kind, 'venv')

    def test_noninteractive_missing_manager_asks_for_explicit_choice(self):
        with mock.patch.object(env, 'available_managers', return_value={}), mock.patch.object(env, 'install_manager') as install, mock.patch.dict(os.environ, {'PLATFORM_ROOT':str(self.paths.root)}):
            result = CliRunner().invoke(app, ['init', '--root', str(self.paths.root)])
        self.assertEqual(result.exit_code, 1)
        self.assertIn('Ask the user', ' '.join(result.output.split()))
        install.assert_not_called()

    def test_explicit_conda_install_uses_official_download_and_local_prefix(self):
        prefix = self.paths.internal_dir() / 'conda'
        executable = prefix / 'bin/conda'
        executable.parent.mkdir(parents=True)
        executable.touch()
        with mock.patch.object(env.os, 'name', 'posix'), mock.patch.object(env.platform, 'system', return_value='Linux'), mock.patch.object(env.platform, 'machine', return_value='aarch64'), mock.patch.object(env.urllib.request, 'urlopen', return_value=io.BytesIO(b'installer')) as download, mock.patch.object(env, 'run') as run:
            self.assertEqual(env.install_manager(self.paths, 'conda'), str(executable))
        self.assertEqual(download.call_args.args[0], 'https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-aarch64.sh')
        self.assertEqual(run.call_args.args[0][-3:], ['-b', '-p', prefix])

    def test_windows_conda_and_venv_interpreters_have_different_layouts(self):
        directory = self.paths.root / 'env/example'
        with mock.patch.object(env, 'os') as windows:
            windows.name = 'nt'
            self.assertEqual(env.python_in(directory, 'conda'), directory / 'python.exe')
            self.assertEqual(env.python_in(directory, 'uv'), directory / 'Scripts/python.exe')
            self.assertEqual(env.python_in(directory, 'venv'), directory / 'Scripts/python.exe')
