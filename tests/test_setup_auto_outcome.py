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
from cli import models
import backend_installer
import config_manager

ROOT = Path(__file__).resolve().parents[1]


def _config(settings):
    config = Mock()
    config.default_config = {'recording_mode': 'toggle'}
    config.get_setting.side_effect = lambda key, default=None: settings.get(key, default)
    config.set_setting.side_effect = settings.__setitem__
    config.save_config.return_value = True
    return config


class AutoSetupOutcomeTests(unittest.TestCase):
    def _run(self, backend='cpu', model=None, downloaded=True, valid=True, no_systemd=False,
             service_installed=True, running=True, validated=True, restarted=True, settings=None):
        settings = dict(settings or {})
        args = types.SimpleNamespace(backend=backend, model=model, no_waybar=True,
                                     no_systemd=no_systemd)
        self.calls = {}
        out = io.StringIO()
        with patch.object(install, '_check_mise_active', return_value=(False, '')), \
             patch.object(backend_installer, 'install_backend', return_value=True), \
             patch.object(backend_installer, 'detect_gpu_type', return_value='cpu'), \
             patch.object(backend_installer, 'download_pywhispercpp_model',
                          return_value=downloaded) as download, \
             patch.object(models, 'download_faster_whisper_model',
                          return_value=downloaded) as fw_download, \
             patch.object(install, 'check_model_validity', return_value=valid), \
             patch.object(install, '_verify_backend_installation', return_value=True), \
             patch.object(install, '_verify_config_created', return_value=True), \
             patch.object(install, '_verify_service_running', return_value=running), \
             patch.object(install, '_shortcut_lacks_keyboard_access', return_value=False), \
             patch.object(config_manager, 'ConfigManager', return_value=_config(settings)), \
             patch.object(install, 'systemd_command', return_value=service_installed) as service, \
             patch.object(install, 'run_command') as systemctl, \
             patch.object(install, 'validate_command', return_value=validated), \
             patch.object(install, 'systemd_restart', return_value=restarted) as restart, \
             contextlib.redirect_stdout(out):
            outcome = install.omarchy_command(args)
        self.calls = dict(download=download, fw_download=fw_download, service=service,
                          systemctl=systemctl, restart=restart)
        return outcome, out.getvalue()

    def test_success_names_the_configured_shortcut(self):
        outcome, text = self._run(settings={'primary_shortcut': 'SUPER+SHIFT+R'})
        self.assertIs(outcome, True)
        self.assertIn('The service is ready', text)
        self.assertIn('Press SUPER+SHIFT+R to start dictating', text)
        self.assertNotIn('steps remaining', text)
        self.calls['restart'].assert_called_once()

    def test_failed_download_skips_the_service_and_lists_repairs(self):
        outcome, text = self._run(model='small', downloaded=False)
        self.assertIs(outcome, False)
        self.assertIn('Setup finished with steps remaining', text)
        self.assertIn('hyprwhspr model download small', text)
        self.assertIn('hyprwhspr systemd install', text)
        self.assertNotIn('start dictating', text)
        self.calls['service'].assert_not_called()
        self.calls['systemctl'].assert_not_called()
        self.calls['restart'].assert_not_called()

    def test_corrupt_model_fails_the_integrity_check(self):
        outcome, text = self._run(valid=False)
        self.assertIs(outcome, False)
        self.assertIn('hyprwhspr model download base', text)
        self.calls['service'].assert_not_called()

    def test_faster_whisper_download_failure_is_required(self):
        outcome, text = self._run(backend='faster-whisper', model='tiny', downloaded=False)
        self.assertIs(outcome, False)
        self.assertIn('hyprwhspr model download tiny', text)
        self.calls['service'].assert_not_called()

    def test_service_validation_and_restart_failures_are_reported(self):
        cases = (
            (dict(service_installed=False), 'hyprwhspr systemd install'),
            (dict(running=False), 'hyprwhspr systemd install'),
            (dict(validated=False), 'hyprwhspr validate'),
            (dict(restarted=False), 'systemctl --user restart hyprwhspr'),
        )
        for kwargs, repair in cases:
            with self.subTest(**kwargs):
                outcome, text = self._run(**kwargs)
                self.assertIs(outcome, False)
                self.assertIn('Setup finished with steps remaining', text)
                self.assertIn(repair, text)

    def test_stopped_service_is_not_restarted(self):
        self._run(running=False)
        self.calls['restart'].assert_not_called()

    def test_skipped_service_is_complete_but_not_ready(self):
        outcome, text = self._run(no_systemd=True)
        self.assertIs(outcome, True)
        self.assertIn('Installation complete', text)
        self.assertIn('Start the service: hyprwhspr systemd install', text)
        self.assertNotIn('service is ready', text)
        self.assertNotIn('1. Press', text)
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
        for argv in (['setup', 'auto'], ['install', 'auto']):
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
