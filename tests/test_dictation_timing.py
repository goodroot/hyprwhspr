"""The timing line: numbers for a dictation that landed, and never its words."""
import re
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'lib' / 'src'))

from dictation_timing import format_timing
from tests.test_suspend_resume_recovery import _import_main_isolated, patch_app_global
from text_injector import InjectionOutcome


class FormatTimingTests(unittest.TestCase):
    def test_line(self):
        self.assertEqual(
            format_timing(audio=46.23, wake=0.0001, transcribe=0.412, paste=0.306, total=0.981),
            '[TIMING] 46.2s audio · transcribe 0.41s · paste 0.31s · total 0.98s')

    def test_a_model_load_gets_its_own_part(self):
        self.assertIn(' · model load 1.90s · transcribe ',
                      format_timing(audio=5, wake=1.9, transcribe=0.4, paste=0.3, total=2.7))


class DictationTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_cls = _import_main_isolated().hyprwhsprApp

    def _app(self, text='secret words', outcome=InjectionOutcome.INJECTED):
        app = self.app_cls.__new__(self.app_cls)
        app._recording_lock = threading.Lock()
        app._cancel_pending_hide_lock = threading.Lock()
        app._recording_session = object()
        app._current_language_override = None
        app.is_processing = False
        app.is_recording = True
        app._continuous_flush_lock = threading.Lock()
        app._continuous_transcription_done = threading.Event()
        app._continuous_transcription_done.set()
        app._continuous_cancelled = False
        app.audio_capture = mock.Mock(sample_rate=10)
        app.audio_capture.flush_buffer.return_value = [0.25] * 20
        app.audio_manager = mock.Mock()
        app.config = types.SimpleNamespace(
            get_setting=lambda key, default=None: default, get_hallucination_markers=lambda: ['[BLANK]'])
        app.whisper_manager = mock.Mock()
        app.whisper_manager.transcribe_audio.return_value = text
        app._inject_text = mock.Mock(return_value=outcome)
        app._finish_live_typing = mock.Mock(return_value=None)
        app._is_zero_volume = mock.Mock(return_value=False)
        for name in ('_get_processing_context', '_notify_capture', '_clear_mic_osd_preview_text',
                     '_show_result_and_hide', '_keep_unsent_audio', '_save_debug_recording', '_alert_result'):
            setattr(app, name, mock.Mock())
        return app

    def _timing(self, app, run):
        lines = []
        with patch_app_global(self.app_cls, 'log', lines.append):
            run(app)
        return [line for line in lines if line.startswith('[TIMING]')]

    @staticmethod
    def _process(app):
        app._process_audio([0.25] * 20, stopped_at=time.monotonic() - 3)

    @staticmethod
    def _flush(app):
        app._continuous_flush_audio(app._recording_session)
        assert app._continuous_transcription_done.wait(timeout=2)

    def test_a_paste_logs_one_line_without_the_words(self):
        for run in (self._process, self._flush):
            with self.subTest(run=run.__name__):
                line, = self._timing(self._app(), run)
                self.assertRegex(line, r'^\[TIMING\] 2\.0s audio · transcribe \d')
                self.assertNotIn('secret', line)

    def test_total_counts_from_the_stop(self):
        line, = self._timing(self._app(), self._process)
        self.assertGreaterEqual(float(re.search(r'total ([\d.]+)s', line)[1]), 3.0)

    def test_live_typing_is_timed(self):
        app = self._app()
        app._finish_live_typing.return_value = InjectionOutcome.INJECTED
        self.assertEqual(len(self._timing(app, self._process)), 1)

    def test_nothing_pasted_logs_nothing(self):
        cases = {
            'failed': self._app(outcome=InjectionOutcome.FAILED),
            'clipboard': self._app(outcome=InjectionOutcome.CLIPBOARD),
            'empty': self._app(text=''),
            'hallucination': self._app(text='[BLANK]'),
        }
        asleep = self._app()
        asleep._model_idle_unloaded = True
        cases['model never loaded'] = asleep
        for name, app in cases.items():
            for run in (self._process, self._flush):
                app.is_processing = False
                with self.subTest(case=name, run=run.__name__):
                    self.assertEqual(self._timing(app, run), [])

    def test_waiting_for_the_model_is_named(self):
        app = self._app()
        app._await_model_wake = mock.Mock(side_effect=lambda **_: time.sleep(0.06) or True)
        line, = self._timing(app, self._process)
        self.assertIn('model load 0.', line)


if __name__ == '__main__':
    unittest.main()
