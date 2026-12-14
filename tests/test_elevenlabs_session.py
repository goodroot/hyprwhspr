"""ElevenLabs realtime session: handshake options and the wait for the final transcript."""
import enum
import threading
import time
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib" / "src"))
sys.path.insert(0, str(ROOT / "lib"))

from elevenlabs_realtime_client import ElevenLabsRealtimeClient


def fake_sdk(sent_options, commits=()):
    """An `elevenlabs` module whose realtime.connect records its options and
    starts the session at once. Each commit() replays `commits`: (delay, text)
    committed transcripts, delays counted from the commit."""

    class RealtimeEvents(enum.Enum):
        SESSION_STARTED = 'session_started'
        PARTIAL_TRANSCRIPT = 'partial_transcript'
        COMMITTED_TRANSCRIPT = 'committed_transcript'
        COMMITTED_TRANSCRIPT_WITH_TIMESTAMPS = 'committed_transcript_with_timestamps'
        ERROR = 'error'
        CLOSE = 'close'

    class AudioFormat(enum.Enum):
        PCM_16000 = 'pcm_16000'

    class CommitStrategy(enum.Enum):
        VAD = 'vad'

    class Connection:
        def __init__(self):
            self.handlers = {}

        def on(self, event, handler):
            self.handlers[event] = handler
            if event is RealtimeEvents.SESSION_STARTED:
                handler({'session_id': 'test'})

        async def commit(self):
            def replay():
                start = time.monotonic()
                for delay, text in commits:
                    time.sleep(max(0.0, start + delay - time.monotonic()))
                    self.handlers[RealtimeEvents.COMMITTED_TRANSCRIPT]({'text': text})
            threading.Thread(target=replay, daemon=True).start()

        async def close(self):
            pass

    class Realtime:
        async def connect(self, options):
            sent_options.append(dict(options))
            return Connection()

    class ElevenLabs:
        def __init__(self, api_key=None):
            self.speech_to_text = types.SimpleNamespace(realtime=Realtime())

    return types.SimpleNamespace(
        ElevenLabs=ElevenLabs,
        RealtimeEvents=RealtimeEvents,
        RealtimeAudioOptions=dict,
        AudioFormat=AudioFormat,
        CommitStrategy=CommitStrategy,
    )


class NoVerbatimTests(unittest.TestCase):
    def connect_with(self, settings):
        sent = []
        client = ElevenLabsRealtimeClient()
        client.configure(lambda key, default=None: settings.get(key, default))
        with mock.patch.dict(sys.modules, {'elevenlabs': fake_sdk(sent)}):
            try:
                self.assertTrue(client.connect('wss://unused', 'key', 'scribe_v2_realtime'))
            finally:
                client.close()
        self.assertEqual(len(sent), 1)
        return sent[0]

    def test_enabled_sends_no_verbatim(self):
        options = self.connect_with({'elevenlabs_no_verbatim': True})
        self.assertIs(options.get('no_verbatim'), True)

    def test_default_leaves_verbatim_transcript(self):
        options = self.connect_with({})
        self.assertNotIn('no_verbatim', options)



class StopWaitTests(unittest.TestCase):
    """After stop, the final transcript returns as soon as ElevenLabs is done."""

    def stop_with(self, commits):
        client = ElevenLabsRealtimeClient()
        with mock.patch.dict(sys.modules, {'elevenlabs': fake_sdk([], commits)}):
            self.assertTrue(client.connect('wss://unused', 'key', 'scribe_v2_realtime'))
            try:
                client._audio_activity_id += 1  # audio was sent since the last transcript
                start = time.monotonic()
                text = client.commit_and_get_text(timeout=5)
                return text, time.monotonic() - start
            finally:
                client.close()

    def test_returns_without_a_long_quiet_wait(self):
        text, elapsed = self.stop_with([(0.05, 'Meet at four.')])
        self.assertEqual(text, 'Meet at four.')
        # Was a fixed 0.6 s after the last segment
        self.assertLess(elapsed, 0.4)

    def test_segment_right_behind_the_first_is_kept(self):
        # Seen in the field: a second commit 31 ms after the first
        text, _ = self.stop_with([(0.05, 'Meet at four.'), (0.08, 'Bring the slides.')])
        self.assertIn('Meet at four.', text)
        self.assertIn('Bring the slides.', text)


if __name__ == '__main__':
    unittest.main()
