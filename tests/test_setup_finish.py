"""The shared end of setup: model, one service start, validation, summary."""
import contextlib
import io
import unittest
from unittest.mock import Mock, patch

from tests.test_setup_command_scope import setup  # noqa: F401  (installs import stubs)
from cli import setup_finish
from cli.setup_finish import Remaining


class EnsureModelTests(unittest.TestCase):
    def _ensure(self, backend, model, ok=True):
        remaining = Remaining()
        with patch.object(setup_finish, 'download_model', return_value=ok) as whisper, \
             patch.object(setup_finish, 'download_faster_whisper_model', return_value=ok) as fw:
            ready = setup_finish.ensure_model(backend, model, remaining)
        return ready, remaining, whisper, fw

    def test_routes_each_whisper_family(self):
        for backend in ('pywhispercpp', 'cpu', 'nvidia', 'vulkan'):
            ready, _, whisper, fw = self._ensure(backend, 'small')
            self.assertTrue(ready)
            whisper.assert_called_once_with('small')
            fw.assert_not_called()
        ready, _, whisper, fw = self._ensure('faster-whisper', 'tiny')
        fw.assert_called_once_with('tiny')
        whisper.assert_not_called()

    def test_other_backends_and_no_selection_need_nothing(self):
        for backend, model in (('onnx-asr', 'x'), ('qwen3-asr', 'x'), ('cpu', None)):
            ready, remaining, whisper, fw = self._ensure(backend, model)
            self.assertTrue(ready)
            self.assertFalse(remaining)
            whisper.assert_not_called()
            fw.assert_not_called()

    def test_failure_is_a_required_step(self):
        ready, remaining, _, _ = self._ensure('cpu', 'base', ok=False)
        self.assertFalse(ready)
        self.assertEqual(remaining.required, ['Download the model: hyprwhspr model download base'])


class StartServiceTests(unittest.TestCase):
    def _start(self, requested=True, model_ready=True, installed=True, running=True, manual=False):
        remaining = Remaining()
        with patch.object(setup_finish, 'setup_systemd', return_value=installed) as service, \
             patch.object(setup_finish, '_is_service_running_via_systemd', return_value=running), \
             patch.object(setup_finish, '_is_running_manually', return_value=manual), \
             patch.object(setup_finish, 'log_warning') as warning, \
             contextlib.redirect_stdout(io.StringIO()):
            started = setup_finish.start_service(requested, model_ready, remaining)
        return started, remaining, service, warning

    def test_one_start_or_restart(self):
        started, remaining, service, _ = self._start()
        self.assertTrue(started)
        self.assertFalse(remaining)
        service.assert_called_once_with('install')

    def test_missing_model_holds_the_service(self):
        started, remaining, service, _ = self._start(model_ready=False)
        self.assertFalse(started)
        service.assert_not_called()
        self.assertIn('hyprwhspr systemd install', remaining.required[0])

    def test_install_failure_or_stopped_service_is_required(self):
        for kwargs in ({'installed': False}, {'running': False}):
            with self.subTest(**kwargs):
                started, remaining, _, _ = self._start(**kwargs)
                self.assertFalse(started)
                self.assertEqual(len(remaining.required), 1)

    def test_skipped_service_warns_about_a_stale_instance(self):
        started, remaining, service, warning = self._start(requested=False, running=True)
        self.assertFalse(started)
        self.assertFalse(remaining)
        service.assert_not_called()
        self.assertIn('systemctl --user restart hyprwhspr', warning.call_args.args[0])


class ReportTests(unittest.TestCase):
    def _report(self, remaining, service_requested=True, shortcut='CTRL+F9'):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ok = setup_finish.report(remaining, service_requested=service_requested, shortcut=shortcut)
        return ok, out.getvalue()

    def test_clean_run_invites_dictation(self):
        ok, text = self._report(Remaining())
        self.assertTrue(ok)
        self.assertIn('Setup finished.', text)
        self.assertIn('Press CTRL+F9 to try recording.', text)

    def test_only_required_steps_fail(self):
        advisory = Remaining()
        advisory.suggest('Log out and back in.')
        ok, text = self._report(advisory)
        self.assertTrue(ok)
        self.assertIn('Setup finished with steps remaining.', text)
        self.assertNotIn('to try recording.', text)

        required = Remaining()
        required.need('Download the model: hyprwhspr model download base')
        ok, text = self._report(required)
        self.assertFalse(ok)
        self.assertIn('hyprwhspr model download base', text)

    def test_duplicate_steps_print_once(self):
        remaining = Remaining()
        remaining.need('Same step')
        remaining.suggest('Same step')
        _, text = self._report(remaining)
        self.assertEqual(text.count('Same step'), 1)

    def test_skipped_service_explains_how_to_start(self):
        ok, text = self._report(Remaining(), service_requested=False)
        self.assertTrue(ok)
        self.assertIn('Start the service: hyprwhspr systemd install', text)
        self.assertNotIn('Press CTRL+F9', text)

    def test_shortcut_label(self):
        config = Mock()
        config.get_setting.side_effect = lambda key, default=None: {
            'external_bindings': False, 'primary_shortcut': 'CTRL+F9'}.get(key, default)
        self.assertEqual(setup_finish.shortcut_label(config), 'CTRL+F9')
        self.assertEqual(setup_finish.shortcut_label(config, bound_here=True), 'Super+Alt+D')
        config.get_setting.side_effect = lambda key, default=None: key == 'external_bindings'
        self.assertEqual(setup_finish.shortcut_label(config), 'your desktop dictation shortcut')


if __name__ == '__main__':
    unittest.main()
