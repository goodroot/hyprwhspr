"""elevenlabs_no_verbatim reaches the Scribe realtime handshake as no_verbatim."""
import enum
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib" / "src"))
sys.path.insert(0, str(ROOT / "lib"))

from elevenlabs_realtime_client import ElevenLabsRealtimeClient


def fake_sdk(sent_options):
    """An `elevenlabs` module whose realtime.connect records its options and
    starts the session at once."""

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
        def on(self, event, handler):
            if event is RealtimeEvents.SESSION_STARTED:
                handler({'session_id': 'test'})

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


if __name__ == '__main__':
    unittest.main()
