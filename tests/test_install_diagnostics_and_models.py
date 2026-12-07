import contextlib
import importlib.util
import io
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'lib'))
sys.path.insert(0, str(ROOT / 'lib' / 'src'))

import backend_installer
from cli import models, status


EXPECTED_PYTHONS = (
    '/usr/bin/python3',
    '/usr/bin/python',
    '/bin/python3',
    '/bin/python',
    '/usr/local/bin/python3',
    '/usr/local/bin/python',
)


class InterpreterContractTests(unittest.TestCase):
    def test_all_interpreter_candidate_lists_match(self):
        self.assertEqual(backend_installer.SYSTEM_PYTHON_CANDIDATES, EXPECTED_PYTHONS)
        commands = {
            'bin/hyprwhspr': (
                "source <(sed -n '/^SYSTEM_PYTHON_CANDIDATES=(/,/^)/p' bin/hyprwhspr); "
                "printf '%s\\n' \"${SYSTEM_PYTHON_CANDIDATES[@]}\""
            ),
            'scripts/install-deps.sh': (
                "source scripts/install-deps.sh; "
                "printf '%s\\n' \"${SYSTEM_PYTHON_CANDIDATES[@]}\""
            ),
        }
        for source, command in commands.items():
            result = subprocess.run(
                ['bash', '-c', command], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(tuple(result.stdout.splitlines()), EXPECTED_PYTHONS, source)

    def test_activated_environment_uses_system_python(self):
        versions = {'/usr/bin/python3': (3, 13), '/managed/python': (3, 12)}
        with (
            mock.patch.object(backend_installer, 'SYSTEM_PYTHON_CANDIDATES',
                              ('/usr/bin/python3',)),
            mock.patch.object(backend_installer.os.path, 'isfile', return_value=True),
            mock.patch.object(backend_installer.os, 'access', return_value=True),
            mock.patch.object(backend_installer, '_get_python_version',
                              side_effect=lambda path: versions[path]),
            mock.patch.object(backend_installer.sys, 'executable', '/managed/python'),
            mock.patch.dict(backend_installer.os.environ, {'VIRTUAL_ENV': '/managed'}, clear=False),
        ):
            selected, _ = backend_installer._find_compatible_python()
        self.assertEqual(selected, '/usr/bin/python3')

    def test_over_new_default_falls_back_to_versioned_system_python(self):
        available = {'/usr/bin/python3', '/usr/bin/python3.15'}
        versions = {'/usr/bin/python3': (3, 16), '/usr/bin/python3.15': (3, 15)}
        with (
            mock.patch.object(backend_installer, 'SYSTEM_PYTHON_CANDIDATES',
                              ('/usr/bin/python3',)),
            mock.patch.object(backend_installer.os.path, 'isfile',
                              side_effect=lambda path: path in available),
            mock.patch.object(backend_installer.os, 'access', return_value=True),
            mock.patch.object(backend_installer, '_get_python_version',
                              side_effect=lambda path: versions[path]),
        ):
            selected, description = backend_installer._find_compatible_python()
        self.assertEqual(selected, '/usr/bin/python3.15')
        self.assertEqual(description, 'Python 3.15')

    def test_install_deps_is_sourceable(self):
        result = subprocess.run(
            ['bash', '-c', 'source scripts/install-deps.sh; declare -F main >/dev/null'],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('Dependency Installation', result.stdout)


class CohereAndModelCommandTests(unittest.TestCase):
    def test_shared_download_has_no_fixed_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv = Path(tmp) / 'venv'
            (venv / 'bin').mkdir(parents=True)
            (venv / 'bin' / 'python').touch()
            completed = types.SimpleNamespace(returncode=0)
            with (
                mock.patch.object(backend_installer, 'VENV_DIR', venv),
                mock.patch.object(backend_installer, 'run_command', return_value=completed) as run,
            ):
                self.assertEqual(
                    backend_installer.download_cohere_transcribe_model('2.0-nano'),
                    (True, None),
                )
        self.assertNotIn('timeout', run.call_args.kwargs)
        env = run.call_args.kwargs['env']
        self.assertEqual(env['HF_HUB_DOWNLOAD_TIMEOUT'], '60')
        self.assertEqual((env['HYPRWHSPR_COHERE_REPO'], env['HYPRWHSPR_COHERE_REVISION']),
                         backend_installer.COHERE_MODELS['2.0-nano'][:2])
        self.assertIn('tests/*', env['HYPRWHSPR_COHERE_IGNORE'].split(','))

    def test_empty_child_diagnostic_falls_back_to_process_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv = Path(tmp) / 'venv'
            (venv / 'bin').mkdir(parents=True)
            (venv / 'bin' / 'python').touch()
            failure = subprocess.CalledProcessError(137, ['python'])
            with (
                mock.patch.object(backend_installer, 'VENV_DIR', venv),
                mock.patch.object(backend_installer, 'run_command', side_effect=failure),
            ):
                success, diagnostic = backend_installer.download_cohere_transcribe_model('2.0')
        self.assertFalse(success)
        self.assertIn('exit status 137', diagnostic)

    def test_manual_cohere_success_clears_failed_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv = Path(tmp) / 'venv'
            (venv / 'bin').mkdir(parents=True)
            (venv / 'bin' / 'python').touch()
            with (
                mock.patch.object(models, '_cohere_python', return_value=(venv / 'bin' / 'python', '')),
                mock.patch.object(models, 'resolve_cohere_install_model', return_value='2.0-nano') as resolve,
                mock.patch.object(models, '_download_cohere', return_value=(True, None)) as download,
                mock.patch.object(models, 'set_install_state') as set_state,
            ):
                self.assertTrue(models.download_cohere_transcribe_model())
                self.assertTrue(models.download_cohere_transcribe_model('2.0'))
                self.assertTrue(models.download_cohere_transcribe_model('auto'))
                self.assertFalse(models.download_cohere_transcribe_model('03-2026'))
        self.assertEqual([c.args[0] for c in download.call_args_list], ['2.0-nano', '2.0', '2.0-nano'])
        # no argument follows the config; an explicit auto overrides it
        self.assertEqual([c.args[1] for c in resolve.call_args_list], [None, 'auto'])
        self.assertEqual(set_state.call_count, 3)

    def test_auto_install_model_follows_the_gpu(self):
        settings = {}
        config = mock.Mock()
        config.get_setting.side_effect = lambda key, default=None: settings.get(key, default)
        for vram, expected, reason in ((0, '2.0-nano', 'no NVIDIA GPU'),
                                       (4 * 2**30, '2.0-nano', '4 GB NVIDIA GPU'),
                                       (16 * 2**30, '2.0', '16 GB NVIDIA GPU')):
            with self.subTest(vram=vram), mock.patch.object(
                    backend_installer, 'gpu_memory_bytes', return_value=vram):
                self.assertEqual(backend_installer.choose_cohere_model(config), (expected, reason))
        with mock.patch.object(backend_installer, 'gpu_memory_bytes', return_value=16 * 2**30) as probe:
            self.assertEqual(backend_installer.choose_cohere_model(config, '2.0-nano'), ('2.0-nano', ''))
            settings['cohere_transcribe_device'] = 'cpu'
            self.assertEqual(backend_installer.choose_cohere_model(config),
                             ('2.0-nano', 'CPU set in config'))
        probe.assert_not_called()  # explicit models and forced CPU never probe

    def test_missing_venv_points_to_setup_without_failing_the_install(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(backend_installer, 'VENV_DIR', Path(tmp) / 'absent'), \
                mock.patch.dict('os.environ', {'HYPRWHSPR_INSTALL_METHOD': 'pacman'}), \
                mock.patch.object(models, '_download_cohere') as download, \
                mock.patch.object(models, 'set_install_state') as set_state, \
                mock.patch.object(models, 'log_error') as error, \
                mock.patch.object(models, 'log_info') as info:
            self.assertFalse(models.download_cohere_transcribe_model('2.0'))
        self.assertIn('Run: hyprwhspr setup', error.call_args.args[0])
        download.assert_not_called()
        set_state.assert_not_called()
        self.assertNotIn('resume', ' '.join(str(c.args) for c in info.call_args_list))

    def test_model_status_flags_a_partial_download(self):
        from backend_utils import COHERE_MODELS
        config = mock.Mock()
        config.get_setting.side_effect = lambda key, default=None: default
        with tempfile.TemporaryDirectory() as hub, \
                mock.patch.dict('os.environ', {'HF_HUB_CACHE': hub}), \
                mock.patch.object(models, 'log_success') as ok, \
                mock.patch.object(models, 'log_warning') as warn, \
                mock.patch.object(models, 'log_info'):
            repo, revision = COHERE_MODELS['2.0'][:2]
            snapshot = Path(hub) / ('models--' + repo.replace('/', '--')) / 'snapshots' / revision
            snapshot.mkdir(parents=True)
            (snapshot / 'model.safetensors').touch()
            models.cohere_transcribe_model_status(config)
        ok.assert_not_called()
        warnings = ' '.join(call.args[0] for call in warn.call_args_list)
        self.assertIn('incomplete', warnings)
        self.assertIn('hyprwhspr model download 2.0', warnings)

    def test_model_status_absence_is_still_command_success(self):
        config = mock.Mock()
        config.get_setting.return_value = 'cohere-transcribe'
        with (
            mock.patch.object(models, 'ConfigManager', return_value=config),
            mock.patch.object(models, 'cohere_transcribe_model_status') as report,
        ):
            self.assertTrue(models.model_command('status'))
        report.assert_called_once_with(config)

    def test_missing_qwen3_runtime_hint_matches_the_install(self):
        import qwen3_asr_runtime
        config = mock.Mock()
        config.get_setting.side_effect = lambda key, default=None: default
        with tempfile.TemporaryDirectory() as tmp:
            cases = (
                ({'HYPRWHSPR_INSTALL_METHOD': 'nix', 'HYPRWHSPR_QWEN3_ASR_RUNTIME': tmp},
                 'Rebuild the hyprwhspr Nix package'),
                ({'HYPRWHSPR_INSTALL_METHOD': 'nix'}, 'extraBackends, or install .#hyprwhspr-qwen'),
                ({}, "Run 'hyprwhspr setup'"),
            )
            for env, hint in cases:
                with (
                    self.subTest(hint=hint),
                    mock.patch.dict('os.environ', env, clear=True),
                    mock.patch.object(qwen3_asr_runtime, 'runtime_installed', return_value=False),
                    mock.patch.object(qwen3_asr_runtime, 'model_installed', return_value=True),
                    mock.patch.object(models, 'log_success'),
                    mock.patch.object(models, 'log_warning'),
                    mock.patch.object(models, 'log_info') as info,
                ):
                    models.qwen3_asr_model_status(config)
                    self.assertIn(hint, info.call_args_list[0].args[0])

    def test_whisper_download_is_not_shadowed_by_parakeet_import(self):
        config = mock.Mock()
        config.get_setting.side_effect = lambda key, default=None: 'cpu' if key == 'transcription_backend' else default
        with (
            mock.patch.object(models, 'ConfigManager', return_value=config),
            mock.patch.object(models, 'download_model', return_value=True) as download,
        ):
            self.assertTrue(models.model_command('download', 'base'))
        download.assert_called_once_with('base')

    def test_unload_and_reload_against_the_unloaded_marker(self):
        config = mock.Mock()
        config.get_setting.return_value = 'cohere-transcribe'
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp) / 'model_unloaded'
            for marked, action, sends in ((True, 'unload', False),    # already unloaded: nothing to send
                                          (False, 'unload', True),    # also pins an idle unload
                                          (True, 'reload', True),
                                          (False, 'reload', True)):   # an idle unload leaves no marker
                with self.subTest(marked=marked, action=action):
                    marker.touch() if marked else marker.unlink(missing_ok=True)
                    with (
                        mock.patch.object(models, 'ConfigManager', return_value=config),
                        mock.patch.object(models, 'MODEL_UNLOADED_FILE', marker),
                        mock.patch.object(models, '_send_model_control', return_value=True) as send,
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        self.assertTrue(models.model_command(action))
                    self.assertEqual(send.called, sends)

    def test_invalid_backend_action_fails(self):
        config = mock.Mock()
        config.get_setting.return_value = 'cohere-transcribe'
        with mock.patch.object(models, 'ConfigManager', return_value=config):
            self.assertFalse(models.model_command('invalid'))

    def test_remote_backend_model_operation_fails(self):
        config = mock.Mock()
        config.get_setting.return_value = 'rest-api'
        with mock.patch.object(models, 'ConfigManager', return_value=config):
            self.assertFalse(models.model_command('download'))

    def test_failed_model_command_exits_nonzero(self):
        spec = importlib.util.spec_from_file_location(
            'hyprwhspr_cli_entry', ROOT / 'lib' / 'cli.py')
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        original = models.model_command
        models.model_command = lambda *_args: False
        try:
            with mock.patch.object(sys, 'argv', ['hyprwhspr', 'model', 'status']):
                with self.assertRaises(SystemExit) as raised:
                    entry.main()
        finally:
            models.model_command = original
        self.assertEqual(raised.exception.code, 1)

    def test_setup_download_failure_records_failed_and_not_completed(self):
        states = []
        with (
            mock.patch.object(backend_installer, 'HYPRWHSPR_ROOT', str(ROOT)),
            mock.patch.object(backend_installer, 'init_state'),
            mock.patch.object(backend_installer, '_check_mise_active', return_value=False),
            mock.patch.object(backend_installer, 'get_state', return_value=''),
            mock.patch.object(backend_installer, 'execute_dependency_plan'),
            mock.patch.object(backend_installer, 'download_cohere_transcribe_model',
                              return_value=(False, 'original download traceback')),
            mock.patch.object(backend_installer, 'set_install_state',
                              side_effect=lambda state, error=None: states.append((state, error))),
            mock.patch.object(backend_installer, 'resolve_cohere_install_model', return_value='2.0-nano'),
        ):
            self.assertFalse(backend_installer.install_backend('cohere-transcribe'))
        self.assertIn(('failed', 'original download traceback'), states)
        self.assertNotIn(('completed', None), states)

    def test_cohere_dependency_failure_prevents_model_download(self):
        states = []
        with (
            mock.patch.object(backend_installer, 'HYPRWHSPR_ROOT', str(ROOT)),
            mock.patch.object(backend_installer, 'init_state'),
            mock.patch.object(backend_installer, '_check_mise_active',
                              return_value=False),
            mock.patch.object(backend_installer, 'get_state', return_value=''),
            mock.patch.object(
                backend_installer, 'execute_dependency_plan',
                side_effect=RuntimeError('inherited pandas ABI mismatch')),
            mock.patch.object(
                backend_installer, 'download_cohere_transcribe_model') as download,
            mock.patch.object(
                backend_installer, 'set_install_state',
                side_effect=lambda state, error=None: states.append((state, error))),
        ):
            self.assertFalse(
                backend_installer.install_backend('cohere-transcribe'))
        download.assert_not_called()
        self.assertTrue(any(
            state == 'failed' and 'pandas ABI mismatch' in (error or '')
            for state, error in states
        ))


class InstallationStatusTests(unittest.TestCase):
    def test_nix_status_ignores_managed_installation_errors(self):
        output = io.StringIO()
        with (
            mock.patch.dict('os.environ', {'HYPRWHSPR_INSTALL_METHOD': 'nix'}),
            mock.patch.object(status, 'get_install_state', side_effect=AssertionError('stale state')),
            mock.patch.object(status, 'run_command', return_value=types.SimpleNamespace(returncode=1)),
            mock.patch.object(status, 'waybar_status'),
            mock.patch.object(status, '_noctalia_detected', return_value=False),
            mock.patch.object(status.paths, 'CONFIG_FILE', Path('/does/not/exist')),
            mock.patch.object(status, 'model_status'),
            mock.patch.object(status, 'check_permissions'),
            mock.patch.object(status, 'ConfigManager', side_effect=RuntimeError),
            contextlib.redirect_stdout(output),
        ):
            status.status_command()
        self.assertIn('Nix-managed', output.getvalue())
        self.assertNotIn('stale state', output.getvalue())

    def test_persisted_diagnostic_appears_in_status(self):
        inactive = types.SimpleNamespace(returncode=1)
        output = io.StringIO()
        with (
            mock.patch.object(status, 'get_install_state',
                              return_value=('failed', 'numpy.dtype size changed')),
            mock.patch.object(status, 'run_command', return_value=inactive),
            mock.patch.object(status, 'waybar_status'),
            mock.patch.object(status, '_noctalia_detected', return_value=False),
            mock.patch.object(status.paths, 'CONFIG_FILE', Path('/does/not/exist')),
            mock.patch.object(status, 'model_status'),
            mock.patch.object(status, 'check_permissions'),
            mock.patch.object(status, 'ConfigManager', side_effect=RuntimeError),
            contextlib.redirect_stdout(output),
        ):
            status.status_command()
        rendered = output.getvalue()
        self.assertIn('[Installation]', rendered)
        self.assertIn('numpy.dtype size changed', rendered)

    def test_long_diagnostic_is_truncated_with_state_path(self):
        inactive = types.SimpleNamespace(returncode=1)
        output = io.StringIO()
        error = '\n'.join(f'line {number}' for number in range(30))
        with (
            mock.patch.object(status, 'get_install_state', return_value=('failed', error)),
            mock.patch.object(status, 'run_command', return_value=inactive),
            mock.patch.object(status, 'waybar_status'),
            mock.patch.object(status, '_noctalia_detected', return_value=False),
            mock.patch.object(status.paths, 'CONFIG_FILE', Path('/does/not/exist')),
            mock.patch.object(status, 'model_status'),
            mock.patch.object(status, 'check_permissions'),
            mock.patch.object(status, 'ConfigManager', side_effect=RuntimeError),
            contextlib.redirect_stdout(output),
        ):
            status.status_command()
        rendered = output.getvalue()
        self.assertIn('line 19', rendered)
        self.assertNotIn('line 20', rendered)
        self.assertIn(str(status.STATE_FILE), rendered)

    def test_noctalia_section_is_skipped_when_shell_absent(self):
        with mock.patch.object(status, 'noctalia_status') as noctalia_status:
            rendered = self._run_status(detected=False, installed=False)
        noctalia_status.assert_not_called()
        self.assertIn('[Noctalia Integration]', rendered)
        self.assertIn('Noctalia not detected', rendered)

    def test_noctalia_section_stays_quiet_when_integration_not_installed(self):
        with mock.patch.object(status, 'noctalia_status') as noctalia_status:
            rendered = self._run_status(detected=True, installed=False)
        noctalia_status.assert_not_called()
        self.assertIn('integration not installed', rendered)

    def test_noctalia_section_reports_status_when_integration_installed(self):
        with mock.patch.object(status, 'noctalia_status') as noctalia_status:
            rendered = self._run_status(detected=True, installed=True)
        noctalia_status.assert_called_once_with()
        self.assertIn('[Noctalia Integration]', rendered)
        self.assertNotIn('Noctalia not detected', rendered)
        self.assertNotIn('integration not installed', rendered)

    def _run_status(self, detected, installed):
        inactive = types.SimpleNamespace(returncode=1)
        output = io.StringIO()
        with (
            mock.patch.object(status, 'get_install_state', return_value=('completed', None)),
            mock.patch.object(status, 'run_command', return_value=inactive),
            mock.patch.object(status, 'waybar_status'),
            mock.patch.object(status, '_noctalia_detected', return_value=detected),
            mock.patch.object(status, '_noctalia_integration_installed',
                              return_value=installed),
            mock.patch.object(status.paths, 'CONFIG_FILE', Path('/does/not/exist')),
            mock.patch.object(status, 'model_status'),
            mock.patch.object(status, 'check_permissions'),
            mock.patch.object(status, 'ConfigManager', side_effect=RuntimeError),
            contextlib.redirect_stdout(output),
        ):
            status.status_command()
        return output.getvalue()


if __name__ == '__main__':
    unittest.main()
