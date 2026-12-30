"""silence_timeout ends a continuous session without touching its chunk pastes (#273)."""
import threading
import types
import unittest
from unittest import mock

import numpy as np

from tests.test_suspend_resume_recovery import _import_main_isolated, app_global, patch_app_global


class LevelFeed:
    """rolling_avg_level replays a script, then stays at its last value."""

    def __init__(self, levels):
        self._levels = list(levels)

    @property
    def rolling_avg_level(self):
        return self._levels.pop(0) if len(self._levels) > 1 else self._levels[0]


class ContinuousAutostopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = _import_main_isolated()

    def _app(self, levels, silence_timeout, chunk_seconds=0.001):
        settings = {
            'continuous_silence_seconds': chunk_seconds,
            'continuous_silence_threshold': 0.5,   # skip noise-floor calibration
            'silence_timeout': silence_timeout,
        }
        app = self.main.hyprwhsprApp.__new__(self.main.hyprwhsprApp)
        app.config = types.SimpleNamespace(get_setting=lambda key, default=None: settings.get(key, default))
        app._POLL_INTERVAL = 0.001
        app._recording_lock = threading.Lock()
        app._recording_session = object()
        app._continuous_silence_stop = threading.Event()
        app._continuous_silence_thread = None
        app._continuous_transcription_done = threading.Event()
        app._continuous_transcription_done.set()
        app.audio_capture = LevelFeed(levels)
        app.is_recording = True
        app._continuous_flush_audio = mock.Mock()

        def stop(expected_session=None):
            if expected_session is not None and app._recording_session is not expected_session:
                return
            app.is_recording = False
        app._stop_recording = mock.Mock(side_effect=stop)
        return app

    def _flush_app(self, audio):
        app = self.main.hyprwhsprApp.__new__(self.main.hyprwhsprApp)
        app._recording_lock = threading.Lock()
        app._recording_session = object()
        app._current_language_override = 'en'
        app.is_recording = True
        app._continuous_flush_lock = threading.Lock()
        app._continuous_transcription_done = threading.Event()
        app._continuous_transcription_done.set()
        app._continuous_cancelled = False
        app.audio_capture = mock.Mock()
        app.audio_capture.sample_rate = 10
        app.audio_capture.flush_buffer.return_value = audio
        app.config = types.SimpleNamespace(get_setting=lambda key, default=None: default, get_hallucination_markers=lambda: [])
        app.whisper_manager = mock.Mock()
        app._is_zero_volume = mock.Mock(return_value=False)
        app._save_debug_recording = mock.Mock()
        app._inject_text = mock.Mock()
        app._notify_capture = mock.Mock()
        return app

    def _run(self, app, ticks=None):
        app._continuous_start_silence_monitor()
        thread = app._continuous_silence_thread
        if ticks is not None:   # session that should not end on its own
            threading.Event().wait(ticks * app._POLL_INTERVAL)
            app._continuous_silence_stop.set()
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())

    # Chunks paste after 2 silent ticks; the session stops after 5.
    def test_stops_after_timeout_from_last_speech_while_chunks_still_paste(self):
        app = self._app([1.0, 1.0, 0.0], silence_timeout=0.005, chunk_seconds=0.002)
        with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
            self._run(app)
        app._stop_recording.assert_called_once_with(expected_session=app._recording_session)
        app._continuous_flush_audio.assert_called_once_with(app._recording_session)  # silence after the pause did not flush

    def test_speech_resets_the_stop_timer(self):
        app = self._app([1.0] + [0.0] * 4 + [1.0] + [0.0] * 5, silence_timeout=0.005, chunk_seconds=0.002)
        with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
            self._run(app)
        app._stop_recording.assert_called_once_with(expected_session=app._recording_session)
        self.assertEqual(app._continuous_flush_audio.call_count, 2)

    def test_quiet_room_never_pastes_or_stops(self):
        for levels, timeout, chunks in (([0.0], 0.005, 0), ([1.0, 0.0], 0, 1)):
            with self.subTest(levels=levels, timeout=timeout):
                app = self._app(levels, silence_timeout=timeout)
                self._run(app, ticks=200)
                app._stop_recording.assert_not_called()
                self.assertEqual(app._continuous_flush_audio.call_count, chunks)

    def test_monitor_marks_a_silent_tail_until_speech_returns(self):
        # Speech, pause (paste), silence: the tail is silent.
        app = self._app([1.0, 0.0], silence_timeout=0, chunk_seconds=0.002)
        self._run(app, ticks=100)
        self.assertIs(app._continuous_silent_tail, app._recording_session)
        # Speech again after the paste: the tail holds words.
        app = self._app([1.0, 0.0, 0.0, 0.0, 1.0], silence_timeout=0, chunk_seconds=0.002)
        self._run(app, ticks=100)
        self.assertIsNone(app._continuous_silent_tail)
        # Nothing said, or a paste that could not start: not a silent tail.
        app = self._app([0.0], silence_timeout=0)
        self._run(app, ticks=100)
        self.assertIsNone(app._continuous_silent_tail)
        app = self._app([1.0, 0.0], silence_timeout=0, chunk_seconds=0.002)
        app._continuous_flush_audio = mock.Mock(return_value=False)
        with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
            self._run(app, ticks=100)
        self.assertIsNone(app._continuous_silent_tail)

    def _process_app(self, transcript, markers=None):
        app = self.main.hyprwhsprApp.__new__(self.main.hyprwhsprApp)
        app.config = types.SimpleNamespace(get_setting=lambda key, default=None: default, get_hallucination_markers=lambda: markers)
        app._cancel_pending_hide_lock = threading.Lock()
        app._live_typing = None
        app._recording_lock = threading.Lock()
        app.is_processing = False
        app._current_language_override = None
        app.audio_capture = types.SimpleNamespace(sample_rate=16000)
        app.audio_manager = mock.Mock()
        app._recording_control_server = mock.Mock()
        app._recording_control_server.is_trace_capture.return_value = False
        app._notify_capture = mock.Mock()
        app._show_result_and_hide = mock.Mock()
        app._clear_mic_osd_preview_text = mock.Mock()
        app._inject_text = mock.Mock()
        app.whisper_manager = types.SimpleNamespace(transcribe_audio=mock.Mock(return_value=transcript))
        return app

    def test_empty_silent_tail_is_not_an_error(self):
        for transcript, markers in (("", None), ("Thank you.", ["Thank you."])):
            with self.subTest(transcript=transcript):
                app = self._process_app(transcript, markers)
                with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
                    app._process_audio([0.0], silent_tail=True)
                app.audio_manager.play_error_sound.assert_not_called()
                app._inject_text.assert_not_called()
                self.assertEqual({c.args for c in app._show_result_and_hide.call_args_list}, {(True,)})
                self.assertFalse(app.is_processing)

                app = self._process_app(transcript, markers)   # same result, words expected
                with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
                    app._process_audio([0.0])
                app.audio_manager.play_error_sound.assert_called_once()
                self.assertEqual({c.args for c in app._show_result_and_hide.call_args_list}, {(False,)})

    def test_hallucination_result_is_shown_once(self):
        app = self._process_app("Thank you.", ["Thank you."])
        with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
            app._process_audio([0.0])
        app._show_result_and_hide.assert_called_once_with(False, detail='empty', generation=0)
        self.assertFalse(app.is_processing)

    def test_stop_tells_processing_about_a_silent_tail(self):
        for marked in (True, False):
            with self.subTest(marked=marked):
                app = self.main.hyprwhsprApp.__new__(self.main.hyprwhsprApp)
                app._recording_lock = threading.Lock()
                app._recording_finalizing = threading.Event()
                app._recording_session = session = object()
                app._continuous_silent_tail = session if marked else object()
                app._continuous_pasted = session
                app.is_recording = True
                app._ptt_press_time = None
                app._ptt_locked = False
                app._current_language_override = None
                app._live_typing = None
                for name in ('_autostop_stop_silence_monitor', '_clear_mic_osd_preview_text',
                             '_set_visualizer_state', '_stop_audio_level_monitoring',
                             '_write_recording_status', '_restore_recording_playback',
                             '_wait_for_start_settled', '_save_debug_recording', '_process_audio'):
                    setattr(app, name, mock.Mock())
                app._is_zero_volume = mock.Mock(return_value=False)
                app.audio_manager = mock.Mock()
                app.audio_capture = mock.Mock()
                app.audio_capture.stop_recording.return_value = audio = [0.1]
                with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
                    app._stop_recording()
                app._process_audio.assert_called_once_with(audio, silent_tail=marked, stopped_at=mock.ANY)
                self.assertFalse(app._recording_finalizing.is_set())

    def test_batch_and_continuous_keep_request_language_until_delivery(self):
        for continuous in (False, True):
            for default, override in (('en', 'fr'), ('fr', 'en')):
                with self.subTest(continuous=continuous, default=default, override=override):
                    app = (self._flush_app(np.ones(10, dtype=np.float32)) if continuous
                           else self._process_app('words'))
                    app.config.get_setting = lambda key, fallback=None: default if key == 'language' else fallback
                    app._current_language_override = override
                    app._current_processing_context = app._get_processing_context()
                    captured = app._current_processing_context

                    def transcribe(*args, **kwargs):
                        self.assertEqual(kwargs['language_override'], override)
                        # Cleanup or a changed configuration cannot relabel this result.
                        app._current_language_override = None
                        app._current_processing_context = None
                        return 'words'

                    app.whisper_manager.transcribe_audio.side_effect = transcribe
                    if continuous:
                        self.assertTrue(app._continuous_flush_audio(app._recording_session))
                        self.assertTrue(app._continuous_transcription_done.wait(timeout=2))
                    else:
                        app._process_audio([0.1])
                    app._inject_text.assert_called_once_with('words', context=captured)
                    self.assertEqual(captured.output_language, override)

    def test_silent_tail_needs_a_chunk_that_was_delivered(self):
        failed = app_global(self.main.hyprwhsprApp, 'InjectionOutcome').FAILED
        for transcript, outcome, delivered in (("words", None, True), ("words", failed, False), ("", None, False)):
            with self.subTest(transcript=transcript, outcome=outcome):
                app = self._flush_app(np.ones(10, dtype=np.float32))
                app._continuous_pasted = None
                app.whisper_manager.transcribe_audio.return_value = transcript
                app._inject_text.return_value = outcome
                session = app._recording_session
                with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
                    self.assertTrue(app._continuous_flush_audio(session))
                    self.assertTrue(app._continuous_transcription_done.wait(timeout=2))
                self.assertEqual(app._continuous_pasted is session, delivered)

    def test_only_a_lost_chunk_clears_an_earlier_delivery(self):
        failed = app_global(self.main.hyprwhsprApp, 'InjectionOutcome').FAILED
        # (transcript or error, injection outcome, delivery record kept)
        for result, outcome, kept in (("", None, True),                  # a cough: nothing was lost
                                      ("Thank you.", None, True),        # a hallucination: likewise
                                      ("words", failed, False),
                                      (RuntimeError("boom"), None, False)):
            with self.subTest(result=result, outcome=outcome):
                app = self._flush_app(np.ones(10, dtype=np.float32))
                app.config = types.SimpleNamespace(get_setting=lambda key, default=None: default, get_hallucination_markers=lambda: ["Thank you."])
                session = app._recording_session
                app._continuous_pasted = session                 # chunk 1 was pasted
                app.whisper_manager.transcribe_audio.side_effect = (
                    result if isinstance(result, Exception) else lambda *a, **k: result)
                app._inject_text.return_value = outcome
                with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
                    self.assertTrue(app._continuous_flush_audio(session))
                    self.assertTrue(app._continuous_transcription_done.wait(timeout=2))
                self.assertEqual(app._continuous_pasted is session, kept)

    def test_stop_lets_a_chunk_in_flight_paste_before_the_tail(self):
        app = self.main.hyprwhsprApp.__new__(self.main.hyprwhsprApp)
        app._recording_lock = threading.Lock()
        app._recording_finalizing = threading.Event()
        app._recording_session = session = object()
        app._continuous_silent_tail = session
        app._continuous_pasted = None
        app._continuous_transcription_done = threading.Event()   # a chunk is still transcribing
        app.is_recording = True
        app._ptt_press_time = None
        app._ptt_locked = False
        app._current_language_override = None
        app._live_typing = None
        order = []
        for name in ('_autostop_stop_silence_monitor', '_clear_mic_osd_preview_text',
                     '_set_visualizer_state', '_stop_audio_level_monitoring',
                     '_write_recording_status', '_restore_recording_playback',
                     '_wait_for_start_settled', '_save_debug_recording'):
            setattr(app, name, mock.Mock())
        app._process_audio = mock.Mock(side_effect=lambda *a, **k: order.append('tail'))
        app._is_zero_volume = mock.Mock(return_value=False)
        app.audio_manager = mock.Mock()
        app.audio_capture = mock.Mock()
        app.audio_capture.stop_recording.side_effect = lambda: order.append('mic off') or [0.1]

        def chunk_finishes(timeout=None):
            order.append('chunk')
            app._continuous_pasted = session
            app._continuous_transcription_done.set()
            return True

        # Complete the chunk only when stop waits for it. A timer can fire
        # before capture stops on a busy runner, without any runtime bug.
        with mock.patch.object(app._continuous_transcription_done, 'wait',
                               side_effect=chunk_finishes) as wait, \
             patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
            app._stop_recording()
        wait.assert_called_once_with(timeout=app._MODEL_WAKE_TIMEOUT)
        self.assertEqual(order, ['mic off', 'chunk', 'tail'])
        # ...and the tail is judged with the chunk's delivery known
        app._process_audio.assert_called_once_with([0.1], silent_tail=True, stopped_at=mock.ANY)

    def test_playback_returns_after_the_mic_is_off_and_before_anything_slow(self):
        for failure in (None, RuntimeError('capture stop failed')):
            with self.subTest(failure=failure):
                app = self.main.hyprwhsprApp.__new__(self.main.hyprwhsprApp)
                app._recording_lock = threading.Lock()
                app._recording_finalizing = threading.Event()
                app._recording_session = session = object()
                app.is_recording = True
                app._ptt_press_time = None
                app._ptt_locked = False
                app._current_language_override = None
                app._live_typing = None
                order = []
                for name in ('_autostop_stop_silence_monitor', '_clear_mic_osd_preview_text',
                             '_set_visualizer_state', '_stop_audio_level_monitoring',
                             '_write_recording_status', '_save_debug_recording',
                             '_notify_capture', '_show_result_and_hide',
                             '_continuous_stop_silence_monitor'):
                    setattr(app, name, mock.Mock())
                app._wait_for_start_settled = lambda: order.append('start settled')
                app._restore_recording_playback = mock.Mock(
                    side_effect=lambda *a: order.append('playback'))
                app._process_audio = lambda *a, **k: order.append('transcribe')
                app._is_zero_volume = mock.Mock(return_value=False)
                app.whisper_manager = mock.Mock()
                app.audio_manager = mock.Mock()
                app.audio_manager.play_stop_sound.side_effect = lambda: order.append('stop sound')
                app.audio_capture = mock.Mock()

                def stop():
                    order.append('mic off')
                    if failure:
                        raise failure
                    return [0.1]
                app.audio_capture.stop_recording.side_effect = stop
                with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
                    app._stop_recording()
                expected = ['start settled', 'mic off', 'playback']
                if not failure:
                    expected += ['stop sound', 'transcribe']
                self.assertEqual(order, expected)
                app._restore_recording_playback.assert_called_once_with(session)

    def test_stop_does_not_wait_on_a_model_load(self):
        app = self._flush_app(np.ones(10, dtype=np.float32))
        app._continuous_silence_stop = threading.Event()
        app._continuous_silence_thread = None
        app._await_model_wake = mock.Mock()
        app._continuous_stop_and_wait()
        app._await_model_wake.assert_not_called()        # capture must stop first

    def test_wake_respects_cancel_replacement_and_normal_stop(self):
        for state in ('cancelled', 'replaced', 'stopped'):
            for ready in (False, True):
                with self.subTest(state=state, ready=ready):
                    audio = np.ones(10, dtype=np.float32)
                    app = self._flush_app(audio)
                    entered = threading.Event()
                    release = threading.Event()
                    app._keep_unsent_audio = mock.Mock()
                    app.whisper_manager.transcribe_audio.return_value = 'words'
                    delivery = app._continuous_pasted = object()

                    def wake():
                        entered.set()
                        release.wait(timeout=2)
                        return ready

                    app._await_model_wake = wake
                    self.assertTrue(app._continuous_flush_audio(app._recording_session))
                    try:
                        self.assertTrue(entered.wait(timeout=2))
                        with app._recording_lock:
                            app.is_recording = False
                            if state == 'cancelled':
                                app._continuous_cancelled = True
                            elif state == 'replaced':
                                app._recording_session = object()
                    finally:
                        release.set()
                    self.assertTrue(app._continuous_transcription_done.wait(timeout=2))
                    # The event is set just before releasing the flush lock.
                    self.assertTrue(app._continuous_flush_lock.acquire(timeout=2))
                    app._continuous_flush_lock.release()
                    if state != 'stopped':
                        app._keep_unsent_audio.assert_not_called()
                        app.whisper_manager.transcribe_audio.assert_not_called()
                        app._inject_text.assert_not_called()
                        app._notify_capture.assert_not_called()
                        self.assertIs(app._continuous_pasted, delivery)
                    elif ready:
                        app._keep_unsent_audio.assert_not_called()
                        app._inject_text.assert_called_once_with('words', context=mock.ANY)
                    else:
                        app._keep_unsent_audio.assert_called_once_with(audio)
                        app.whisper_manager.transcribe_audio.assert_not_called()

    def test_words_in_a_tail_marked_silent_are_still_pasted(self):
        app = self._process_app("late words")
        with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
            app._process_audio([0.0], silent_tail=True)
        app._inject_text.assert_called_once_with("late words", context=mock.ANY)

    def test_busy_flush_keeps_the_chunk_pending_for_a_later_pause(self):
        app = self._app([1.0, 0.0], silence_timeout=0, chunk_seconds=0.002)
        app._continuous_flush_audio = mock.Mock(side_effect=[False, True])
        with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
            self._run(app, ticks=100)
        self.assertEqual(app._continuous_flush_audio.call_count, 2)
        app._stop_recording.assert_not_called()

    def test_flush_returns_busy_empty_and_error_outcomes(self):
        busy = self._flush_app(None)
        busy._continuous_flush_lock.acquire()
        self.assertFalse(busy._continuous_flush_audio(busy._recording_session))
        busy.audio_capture.flush_buffer.assert_not_called()
        busy._continuous_flush_lock.release()

        empty = self._flush_app(None)
        self.assertTrue(empty._continuous_flush_audio(empty._recording_session))
        self.assertTrue(empty._continuous_transcription_done.is_set())
        self.assertFalse(empty._continuous_flush_lock.locked())

        failed = self._flush_app(None)
        failed.audio_capture.flush_buffer.side_effect = RuntimeError('capture failed')
        with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
            self.assertFalse(failed._continuous_flush_audio(failed._recording_session))
        self.assertTrue(failed._continuous_transcription_done.is_set())
        self.assertFalse(failed._continuous_flush_lock.locked())

    def test_stale_monitor_flush_does_not_consume_replacement_audio(self):
        app = self._flush_app(None)
        old_session = app._recording_session
        with app._recording_lock:
            app._recording_session = object()
        self.assertFalse(app._continuous_flush_audio(old_session))
        app.audio_capture.flush_buffer.assert_not_called()
        self.assertFalse(app._continuous_flush_lock.locked())

    def test_stale_worker_discards_result_without_finalizing_new_capture(self):
        app = self._flush_app(np.full(10, 0.25, dtype=np.float32))
        entered = threading.Event()
        release = threading.Event()

        def transcribe(*args, **kwargs):
            entered.set()
            release.wait(timeout=2)
            return 'old session text'

        app.whisper_manager.transcribe_audio.side_effect = transcribe
        with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
            app._continuous_flush_audio(app._recording_session)
            self.assertTrue(entered.wait(timeout=1))
            with app._recording_lock:
                app._recording_session = object()
            release.set()
            self.assertTrue(app._continuous_transcription_done.wait(timeout=1))
        app._inject_text.assert_not_called()
        app._notify_capture.assert_not_called()

    def test_each_monitor_generation_owns_its_stop_event(self):
        app = self._app([1.0], silence_timeout=0)
        app._continuous_start_silence_monitor()
        first_event = app._continuous_silence_stop
        first_thread = app._continuous_silence_thread
        app._continuous_start_silence_monitor()
        second_event = app._continuous_silence_stop
        second_thread = app._continuous_silence_thread
        try:
            self.assertIsNot(first_event, second_event)
            self.assertTrue(first_event.is_set())
            self.assertFalse(second_event.is_set())
        finally:
            app._continuous_stop_silence_monitor()
            first_thread.join(timeout=1)
            second_thread.join(timeout=1)

    def test_waits_for_an_in_flight_chunk_and_skips_a_replaced_session(self):
        app = self._app([0.0], silence_timeout=1)
        app._continuous_transcription_done.clear()
        waited = threading.Thread(target=app._continuous_autostop, args=(app._recording_session, 1))
        with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
            waited.start()
            threading.Event().wait(0.05)
            app._stop_recording.assert_not_called()   # chunk still pasting
            app._continuous_transcription_done.set()
            waited.join(timeout=2)
            app._stop_recording.assert_called_once_with(expected_session=app._recording_session)

            app._continuous_autostop(object(), 1)    # a session that already ended
        app._stop_recording.assert_called_once_with(expected_session=app._recording_session)

    def test_stale_autostop_cannot_stop_a_replacement_session(self):
        app = self.main.hyprwhsprApp.__new__(self.main.hyprwhsprApp)
        app._recording_lock = threading.Lock()
        app.is_recording = True
        app._recording_session = object()
        stale_session = object()

        self.main.hyprwhsprApp._stop_recording(app, expected_session=stale_session)

        self.assertTrue(app.is_recording)

    def test_autostop_wait_exits_when_its_session_is_replaced(self):
        app = self._app([0.0], silence_timeout=1)
        done = threading.Event()
        entered_wait = threading.Event()

        class ObservedEvent:
            def wait(self, timeout=None):
                entered_wait.set()
                return done.wait(timeout)

        app._continuous_transcription_done = ObservedEvent()
        old_session = app._recording_session
        thread = threading.Thread(target=app._continuous_autostop, args=(old_session, 1))
        with patch_app_global(self.main.hyprwhsprApp, 'log', mock.Mock()):
            thread.start()
            self.assertTrue(entered_wait.wait(timeout=1))
            with app._recording_lock:
                app._recording_session = object()
            thread.join(timeout=1)
        self.assertFalse(thread.is_alive())
        app._stop_recording.assert_not_called()

    def test_monitor_can_tear_itself_down(self):
        # _stop_recording()'s error cleanup runs on the monitor thread; a self-join
        # raised and skipped the playback restore after it.
        app = self._app([0.0], silence_timeout=0)
        errors = []

        def run():
            try:
                app._continuous_stop_silence_monitor()
            except Exception as e:
                errors.append(e)
        app._continuous_silence_thread = thread = threading.Thread(target=run)
        thread.start()
        thread.join(timeout=2)
        self.assertEqual(errors, [])
        self.assertIsNone(app._continuous_silence_thread)


if __name__ == '__main__':
    unittest.main()
