"""setup auto reports an unusable install honestly; model download follows the config."""
import contextlib
import importlib.util
import io
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tests.test_setup_command_scope import install

# lib/cli.py reads omarchy_command here; the hygiene guard only scans lib/src/cli.
dispatch_target = install
from cli import models, setup_finish
import backend_installer
import config_manager

ROOT = Path(__file__).resolve().parents[1]


def _config(settings):
    config = Mock()
    config.default_config = {'recording_mode': 'toggle'}
    config.get_setting.side_effect = lambda key, default=None: settings.get(key, default)
    config.get_all_settings.side_effect = lambda: dict(settings)
    config.set_setting.side_effect = settings.__setitem__
    config.save_config.return_value = True
    return config


class AutoSetupOutcomeTests(unittest.TestCase):
    def _run(self, backend='cpu', model=None, downloaded=True, no_systemd=False,
             service_installed=True, running=True, validated=True, settings=None, vram=0):
        settings = dict(settings or {})
        args = types.SimpleNamespace(backend=backend, model=model, no_waybar=True,
                                     no_systemd=no_systemd)
        out = io.StringIO()
        with patch.object(install, '_check_mise_active', return_value=(False, '')), \
             patch.object(backend_installer, 'install_backend', return_value=True) as installer, \
             patch.object(backend_installer, 'gpu_memory_bytes', return_value=vram), \
             patch.object(setup_finish, 'ensure_cohere_model', return_value=downloaded) as cohere, \
             patch.object(backend_installer, 'detect_gpu_type', return_value='cpu'), \
             patch.object(backend_installer, 'download_pywhispercpp_model',
                          return_value=downloaded) as download, \
             patch.object(setup_finish, 'download_faster_whisper_model',
                          return_value=downloaded) as fw_download, \
             patch.object(install, '_verify_backend_installation', return_value=True), \
             patch.object(install, '_verify_config_created', return_value=True), \
             patch.object(install, '_shortcut_lacks_keyboard_access', return_value=False), \
             patch.object(config_manager, 'ConfigManager', return_value=_config(settings)), \
             patch.object(setup_finish, 'setup_systemd', return_value=service_installed) as service, \
             patch.object(setup_finish, '_is_service_running_via_systemd', return_value=running), \
             patch.object(setup_finish, '_is_running_manually', return_value=False), \
             patch.object(setup_finish, 'validate_command', return_value=validated), \
             contextlib.redirect_stdout(out):
            outcome = install.omarchy_command(args)
        self.settings = settings
        self.calls = dict(download=download, fw_download=fw_download, service=service, installer=installer, cohere=cohere)
        return outcome, out.getvalue()

    def test_default_selects_cohere_and_reports_hardware_model(self):
        for vram, label in ((0, 'Transcribe 2.0 Nano'), (4, 'Transcribe 2.0 Nano'),
                            (6, 'Transcribe 2.0 ·'), (16, 'Transcribe 2.0 ·')):
            with self.subTest(vram=vram):
                outcome, text = self._run(backend=None, vram=vram * 1024 ** 3)
                self.assertTrue(outcome)
                self.assertIn(label, text)
                self.assertEqual(self.settings['transcription_backend'], 'cohere-transcribe')
                self.assertEqual(self.settings['cohere_transcribe_model'], 'auto')
                self.calls['installer'].assert_called_once_with(
                    'cohere-transcribe', force_rebuild=False, custom_python=None, cohere_model='auto')
                self.calls['cohere'].assert_called_once_with('auto')
                self.calls['download'].assert_not_called()

    def test_explicit_cohere_model_overrides_old_selection(self):
        outcome, text = self._run(backend='cohere-transcribe', model='2.0-nano',
                                  settings={'cohere_transcribe_model': '2.0'})
        self.assertTrue(outcome)
        self.assertEqual(self.settings['cohere_transcribe_model'], '2.0-nano')
        self.assertEqual(self.calls['installer'].call_args.kwargs['cohere_model'], '2.0-nano')
        self.calls['cohere'].assert_called_once_with('2.0-nano')

    def test_forced_cpu_keeps_nano_on_large_gpu(self):
        outcome, text = self._run(backend=None, vram=16 * 1024 ** 3,
                                  settings={'cohere_transcribe_device': 'cpu'})
        self.assertTrue(outcome)
        self.assertIn('Transcribe 2.0 Nano · CPU set in config', text)
        self.assertEqual(self.settings['cohere_transcribe_device'], 'cpu')

    def test_explicit_whisper_backends_remain_available(self):
        for backend, configured in (('vulkan', 'pywhispercpp'), ('faster-whisper', 'faster-whisper')):
            with self.subTest(backend=backend):
                outcome, text = self._run(backend=backend, model='small')
                self.assertTrue(outcome)
                self.assertEqual(self.settings['transcription_backend'], configured)
                self.calls['installer'].assert_called_once_with(
                    backend, force_rebuild=False, custom_python=None)
                self.calls['cohere'].assert_not_called()

    def test_invalid_cohere_model_stops_before_install(self):
        outcome, text = self._run(backend='cohere-transcribe', model='tiny')
        self.assertFalse(outcome)
        self.calls['installer'].assert_not_called()
        self.calls['service'].assert_not_called()

    def test_whisper_model_without_backend_keeps_the_old_pick(self):
        outcome, text = self._run(backend=None, model='base')
        self.assertTrue(outcome)
        self.assertEqual(self.settings['transcription_backend'], 'faster-whisper')
        self.calls['installer'].assert_called_once_with(
            'faster-whisper', force_rebuild=False, custom_python=None)
        self.calls['cohere'].assert_not_called()

    def test_rerun_keeps_the_chosen_cohere_model(self):
        outcome, text = self._run(backend=None, settings={
            'transcription_backend': 'cohere-transcribe', 'cohere_transcribe_model': '2.0-nano'})
        self.assertTrue(outcome)
        self.assertEqual(self.settings['cohere_transcribe_model'], '2.0-nano')
        self.calls['cohere'].assert_called_once_with('2.0-nano')

    def test_switching_to_cohere_starts_from_auto(self):
        outcome, text = self._run(backend=None, settings={
            'transcription_backend': 'faster-whisper', 'cohere_transcribe_model': '2.0'})
        self.assertTrue(outcome)
        self.assertEqual(self.settings['cohere_transcribe_model'], 'auto')

    def test_cohere_download_failure_prevents_service_start(self):
        outcome, text = self._run(backend=None, downloaded=False)
        self.assertFalse(outcome)
        self.calls['service'].assert_not_called()
        self.assertIn('hyprwhspr model download', text)

    def test_success_starts_the_service_once_and_names_the_shortcut(self):
        outcome, text = self._run(settings={'primary_shortcut': 'SUPER+SHIFT+R'})
        self.assertIs(outcome, True)
        self.assertIn('Setup finished.', text)
        self.assertIn('Press SUPER+SHIFT+R to try recording.', text)
        self.assertNotIn('steps remaining', text)
        self.calls['service'].assert_called_once_with('install')
        self.assertEqual(self.calls['download'].call_args.args[0], 'base')

    def test_failed_download_skips_the_service_and_lists_repairs(self):
        outcome, text = self._run(model='small', downloaded=False)
        self.assertIs(outcome, False)
        self.assertIn('Setup finished with steps remaining', text)
        self.assertIn('hyprwhspr model download small', text)
        self.assertIn('hyprwhspr systemd install', text)
        self.assertNotIn('to try recording.', text)
        self.calls['service'].assert_not_called()

    def test_faster_whisper_download_failure_is_required(self):
        outcome, text = self._run(backend='faster-whisper', model='tiny', downloaded=False)
        self.assertIs(outcome, False)
        self.assertIn('hyprwhspr model download tiny', text)
        self.calls['service'].assert_not_called()

    def test_service_and_validation_failures_are_reported(self):
        cases = (
            (dict(service_installed=False), 'hyprwhspr systemd install'),
            (dict(running=False), 'hyprwhspr systemd install'),
            (dict(validated=False), 'hyprwhspr validate'),
        )
        for kwargs, repair in cases:
            with self.subTest(**kwargs):
                outcome, text = self._run(**kwargs)
                self.assertIs(outcome, False)
                self.assertIn('Setup finished with steps remaining', text)
                self.assertIn(repair, text)

    def test_skipped_service_is_complete_but_not_ready(self):
        outcome, text = self._run(no_systemd=True)
        self.assertIs(outcome, True)
        self.assertIn('Start the service: hyprwhspr systemd install', text)
        self.assertNotIn('Press', text)
        self.calls['service'].assert_not_called()


class AutoAliasTests(unittest.TestCase):
    def _main(self, argv):
        spec = importlib.util.spec_from_file_location('hyprwhspr_cli_outcome', ROOT / 'lib' / 'cli.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with patch.object(sys, 'argv', ['hyprwhspr', *argv]), \
             patch.object(dispatch_target, 'omarchy_command', return_value=False) as command, \
             patch('installation.nix_command_error', return_value=None), \
             patch('installation.is_nix_install', return_value=False):
            with self.assertRaises(SystemExit) as exit_:
                cli.main()
        command.assert_called_once()
        return exit_.exception.code

    def test_both_aliases_exit_nonzero_on_incomplete_setup(self):
        for argv in (['setup', 'auto'], ['install', 'auto'],
                     ['setup', 'auto', '--backend', 'cohere-transcribe', '--model', '2.0-nano']):
            with self.subTest(argv=argv):
                self.assertEqual(self._main(argv), 1)


class ModelDownloadDefaultTests(unittest.TestCase):
    def _download(self, backend, settings, explicit=None):
        config = _config(dict(settings, transcription_backend=backend))
        with patch.object(models, 'ConfigManager', return_value=config), \
             patch.object(models, 'download_model', return_value=True) as whisper, \
             patch.object(models, 'download_faster_whisper_model', return_value=True) as fw:
            self.assertTrue(models.model_command('download', explicit))
        config.set_setting.assert_not_called()
        config.save_config.assert_not_called()
        called = whisper if whisper.called else fw
        return called.call_args.args[0], whisper.called

    def test_whisper_uses_the_configured_model(self):
        self.assertEqual(self._download('pywhispercpp', {'model': 'small.en'}), ('small.en', True))
        self.assertEqual(self._download('pywhispercpp', {}), ('base', True))

    def test_faster_whisper_uses_its_own_setting(self):
        settings = {'model': 'small', 'faster_whisper_model': 'large-v3-turbo'}
        self.assertEqual(self._download('faster-whisper', settings), ('large-v3-turbo', False))
        self.assertEqual(self._download('faster-whisper', {'model': 'small'}), ('base', False))

    def test_explicit_name_wins_and_leaves_the_config_alone(self):
        self.assertEqual(self._download('pywhispercpp', {'model': 'small'}, 'tiny'), ('tiny', True))
        self.assertEqual(self._download('faster-whisper', {'faster_whisper_model': 'small'}, 'tiny'),
                         ('tiny', False))


if __name__ == '__main__':
    unittest.main()
