"""A recording starts while its idle realtime socket reconnects.

Capture opens at once; the audio captured before the link lands is held and
reaches the server in order. A failed reconnect ends the recording like a
refused realtime start, and a cancel meanwhile sends nothing.

Driven against the real backend and RealtimeClient over a fake transport
whose handshake the test releases.
"""

import base64
import json
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib" / "src"))
sys.modules.setdefault("websocket", types.SimpleNamespace(WebSocketApp=object))

from backends.realtime_ws_backend import RealtimeWsBackend  # noqa: E402
from realtime_client import RealtimeClient  # noqa: E402
from whisper_manager import WhisperManager  # noqa: E402
from tests import test_early_playback  # noqa: E402
from tests.test_realtime_reconnect_recovery import FakeConfig, _idle_close  # noqa: E402
from tests.test_suspend_resume_recovery import _import_main_isolated  # noqa: E402

RATE = 24000  # the client's output rate, so chunks reach the wire unresampled


class GatedTransport:
    """WebSocket transport whose handshakes wait for the test to open the gate."""

    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()
        self.refuse = False
        self.sent = []

    def WebSocketApp(self, url, on_open=None, on_error=None, on_close=None, **kwargs):
        transport = self

        class Socket:
            def __init__(self):
                self._stop = threading.Event()

            def run_forever(self):
                if not transport.gate.wait(5):
                    return
                if transport.refuse:
                    on_error(self, ConnectionRefusedError("endpoint down"))
                    on_close(self, None, "")
                    return
                on_open(self)
                self._stop.wait(5)

            def close(self):
                self._stop.set()

            def send(self, payload):
                transport.sent.append(json.loads(payload))

        return Socket()

    def audio_values(self):
        """First sample of each audio chunk the server received, in order."""
        return [
            round(int(np.frombuffer(base64.b64decode(event["audio"]), dtype=np.int16)[0]) / 32767, 2)
            for event in list(self.sent)
            if event.get("type") == "input_audio_buffer.append"
        ]


def _chunk(value, seconds=0.01):
    return np.full(int(RATE * seconds), value, dtype=np.float32)


def _idle_backend():
    """A backend whose client connected once and then went idle-closed."""
    transport = GatedTransport()
    client = RealtimeClient(mode="transcribe")
    client._websocket_transport = transport
    client._send_session_update = lambda *a, **k: None
    assert client.connect("wss://example.test/rt", "key", "model")
    _idle_close(client)
    backend = RealtimeWsBackend(WhisperManager(config_manager=FakeConfig()))
    backend._realtime_client = client
    backend._realtime_streaming_callback = lambda chunk: None
    backend._realtime_connect_params = {
        "websocket_url": "wss://example.test/rt",
        "api_key": "key",
        "model_id": "model",
        "instructions": None,
    }
    transport.gate.clear()
    return backend, client, transport


def _wait_for(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class ReconnectingStreamTests(unittest.TestCase):
    def setUp(self):
        self.backend, self.client, self.transport = _idle_backend()
        self.addCleanup(self.client.close)
        self.addCleanup(self.transport.gate.set)

    def start(self):
        callback = self.backend.get_streaming_callback()
        self.assertIsNotNone(callback)
        callback.set_input_sample_rate(RATE)
        return callback

    def test_callback_is_ready_before_the_handshake_lands(self):
        callback = self.start()
        self.assertFalse(callback.settled.is_set())
        self.assertFalse(self.client.connected)

    def test_chunks_captured_before_connect_reach_server_in_order(self):
        callback = self.start()
        for value in (0.1, 0.2, 0.3):
            callback(_chunk(value))
        self.assertEqual(self.transport.audio_values(), [])

        self.transport.gate.set()
        self.assertTrue(callback.settled.wait(2))
        self.assertTrue(callback.live)
        callback(_chunk(0.4))

        self.assertTrue(_wait_for(lambda: len(self.transport.audio_values()) == 4))
        self.assertEqual(self.transport.audio_values(), [0.1, 0.2, 0.3, 0.4])

    def test_next_recording_drops_the_settled_stream(self):
        callback = self.start()
        self.transport.gate.set()
        self.assertTrue(callback.settled.wait(2))

        self.assertIs(self.backend.get_streaming_callback(), self.backend._realtime_streaming_callback)
        self.assertIsNone(self.backend._reconnecting_stream)

    def test_held_audio_is_capped_like_the_client_queue(self):
        self.client.set_max_buffer_seconds(1.0)
        callback = self.start()
        for value in (0.1, 0.2, 0.3):
            callback(_chunk(value, seconds=0.5))

        self.transport.gate.set()
        self.assertTrue(callback.settled.wait(2))

        self.assertTrue(_wait_for(lambda: len(self.transport.audio_values()) == 2))
        self.assertEqual(self.transport.audio_values(), [0.2, 0.3])

    def test_stop_during_reconnect_transcribes_once_the_link_lands(self):
        callback = self.start()
        callback(_chunk(0.1))
        result = []
        with mock.patch.object(self.client, "commit_and_get_text", return_value=" hello ") as commit:
            stopper = threading.Thread(
                target=lambda: result.append(self.backend.transcribe(np.zeros(160))))
            stopper.start()
            stopper.join(0.2)
            self.assertTrue(stopper.is_alive())
            commit.assert_not_called()

            self.transport.gate.set()
            stopper.join(2)
        self.assertEqual(result, ["hello"])
        # The sender thread drains the queue; the mocked commit doesn't wait for it.
        self.assertTrue(_wait_for(lambda: self.transport.audio_values() == [0.1]))

    def test_failed_reconnect_drops_audio_and_reports_failed(self):
        self.transport.refuse = True
        callback = self.start()
        callback(_chunk(0.1))

        self.transport.gate.set()
        self.assertTrue(callback.settled.wait(2))
        self.assertFalse(callback.live)
        callback(_chunk(0.2))

        self.assertEqual(self.backend.last_connect_failure, "failed")
        self.assertEqual(self.backend.transcribe(np.zeros(160)), "")
        self.assertEqual(self.transport.audio_values(), [])

    def test_discard_during_reconnect_sends_nothing(self):
        callback = self.start()
        callback(_chunk(0.1))
        self.backend.discard_audio()

        self.transport.gate.set()
        self.assertTrue(callback.settled.wait(2))
        callback(_chunk(0.2))

        self.assertTrue(self.client.connected)
        time.sleep(0.1)
        self.assertEqual(self.transport.audio_values(), [])

    def test_next_recording_after_the_link_lands_takes_the_connected_path(self):
        callback = self.start()
        self.transport.gate.set()
        self.assertTrue(callback.settled.wait(2))

        self.assertIs(self.backend.get_streaming_callback(),
                      self.backend._realtime_streaming_callback)


class RecordingStartTests(unittest.TestCase):
    """The app opens capture first and settles the recording on the link's outcome."""

    @classmethod
    def setUpClass(cls):
        cls.main = _import_main_isolated()

    # The start-path fixture: every external effect mocked
    app = test_early_playback.EarlyPlaybackTests.app

    def setUp(self):
        self.backend, self.client, self.transport = _idle_backend()
        self.addCleanup(self.client.close)
        self.addCleanup(self.transport.gate.set)
        app = self.app()
        app._recording_control_server = mock.Mock()
        app._recording_control_server.is_trace_capture.return_value = False
        app._recording_control_server.has_capture_subscriber.return_value = False
        app._autostop_stop_silence_monitor = mock.Mock()
        app.whisper_manager.get_realtime_streaming_callback.side_effect = self.backend.get_streaming_callback
        app.whisper_manager.realtime_connect_failure.side_effect = lambda: self.backend.last_connect_failure
        app.whisper_manager.discard_realtime_audio.side_effect = self.backend.discard_audio
        self.opened = threading.Event()
        self.callbacks = []

        def start_capture(streaming_callback=None):
            streaming_callback.set_input_sample_rate(RATE)
            self.callbacks.append(streaming_callback)
            self.opened.set()
            return True

        app.audio_capture.start_recording.side_effect = start_capture
        self.app_under_test = app

    def run_start(self):
        app = self.app_under_test

        def stable(delay):
            app.audio_capture.frames_since_start += 1

        with mock.patch("time.sleep", side_effect=stable):
            app._start_recording()

    def test_capture_opens_before_the_link_and_recording_continues(self):
        app = self.app_under_test
        settled_at_open = []
        open_capture = app.audio_capture.start_recording.side_effect

        def start_capture(streaming_callback=None):
            settled_at_open.append(streaming_callback.settled.is_set())
            self.transport.gate.set()
            return open_capture(streaming_callback=streaming_callback)

        app.audio_capture.start_recording.side_effect = start_capture
        self.run_start()

        self.assertEqual(settled_at_open, [False])
        self.assertTrue(app.is_recording)
        self.assertTrue(self.callbacks[0].live)
        app._notify_zero_volume.assert_not_called()
        app.audio_capture.stop_recording.assert_not_called()
        self.assertTrue(app._start_settled.is_set())

    def test_reconnect_failure_ends_recording_like_an_unavailable_start(self):
        app = self.app_under_test
        self.transport.refuse = True
        open_capture = app.audio_capture.start_recording.side_effect

        def start_capture(streaming_callback=None):
            self.transport.gate.set()
            return open_capture(streaming_callback=streaming_callback)

        app.audio_capture.start_recording.side_effect = start_capture
        self.run_start()

        self.assertFalse(app.is_recording)
        app._notify_zero_volume.assert_called_once_with(
            "Realtime connection failed — check network or provider status", log_level="ERROR")
        app.audio_capture.stop_recording.assert_called_once()
        app.playback_suppressor.restore.assert_called()
        app._hide_mic_osd.assert_called()
        self.assertEqual(app._write_recording_status.call_args.args, (False,))
        app.whisper_manager.transcribe_audio.assert_not_called()
        self.assertTrue(app._start_settled.is_set())
        self.assertFalse(app._recording_starting)

    def test_cancel_during_reconnect_discards_and_injects_nothing(self):
        app = self.app_under_test
        starter = threading.Thread(target=self.run_start)
        starter.start()
        self.assertTrue(self.opened.wait(2))
        callback = self.callbacks[0]
        callback(_chunk(0.1))

        app._cancel_recording()
        self.assertTrue(app._start_settled.is_set())

        self.transport.gate.set()
        self.assertTrue(callback.settled.wait(2))
        callback(_chunk(0.2))
        starter.join(2)
        self.assertFalse(starter.is_alive())

        self.assertFalse(app.is_recording)
        app.audio_capture.stop_recording.assert_called_once()
        app.whisper_manager.transcribe_audio.assert_not_called()
        app.text_injector.inject_text.assert_not_called()
        app._notify_zero_volume.assert_not_called()
        time.sleep(0.1)
        self.assertEqual(self.transport.audio_values(), [])


if __name__ == "__main__":
    unittest.main()
