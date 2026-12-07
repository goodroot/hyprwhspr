import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT / "lib" / "src"))

from backends.cohere_backend import CohereBackend


class FakeConfig:
    def __init__(self, values=None):
        self.values = values or {}

    def get_setting(self, key, default=None):
        return self.values.get(key, default)


class FakeManager:
    def __init__(self, config):
        self.config = config
        self.current_model = None
        self.ready = False
        self._last_use_time = 0.0


class FakeInputs(dict):
    def to(self, device, dtype=None):
        self.moved = (device, dtype)
        return self


class FakeProcessor:
    """Mimics the CohereAsrV2Processor transcription contract."""

    def __init__(self):
        self.requests = []
        self.decoded_chunks = None

    def apply_transcription_request(self, audio, language, transcript_mode):
        self.requests.append((language, transcript_mode, len(audio)))
        return FakeInputs(input_features='features', audio_chunk_index=[(0, None)])

    def decode(self, outputs, skip_special_tokens, audio_chunk_index):
        self.decoded_chunks = audio_chunk_index
        return [' hello ']


class FakeModel:
    device = 'cpu'
    dtype = 'float32'

    def __init__(self):
        self.generate_kwargs = None

    def eval(self):
        return self

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        return 'ids'


def fake_modules(model=None):
    torch = mock.MagicMock()
    torch.cuda.is_available.return_value = False
    loaded = mock.MagicMock()
    loaded.to.return_value = model or FakeModel()
    transformers = mock.MagicMock()
    transformers.AutoModelForSpeechSeq2Seq.from_pretrained.return_value = loaded
    return mock.patch.dict(sys.modules, {"torch": torch, "transformers": transformers})


class CohereLanguageTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch('backends.cohere_backend._cached_model_path', return_value='/cached/cohere')
        patcher.start()
        self.addCleanup(patcher.stop)

    def _backend(self, values=None):
        backend = CohereBackend(FakeManager(FakeConfig(values)))
        backend._cohere_model = FakeModel()
        backend._cohere_processor = FakeProcessor()
        return backend

    def _transcribe(self, backend, language_override=None, sample_rate=16000):
        with fake_modules(), mock.patch("desktop_notify.notify") as notify:
            text = backend.transcribe(np.zeros(sample_rate, dtype=np.float32),
                                      sample_rate=sample_rate, language_override=language_override)
        return text, notify

    def test_unset_language_lets_the_model_detect_it(self):
        backend = self._backend()
        text, _ = self._transcribe(backend)

        self.assertEqual(text, "hello")
        self.assertEqual(backend._cohere_processor.requests, [(None, 'clean', 16000)])

    def test_supported_override_passes_through(self):
        backend = self._backend({"language": "en"})
        self._transcribe(backend, language_override="PT")

        self.assertEqual(backend._cohere_processor.requests[0][0], "pt")

    def test_mode_passes_through_and_bad_mode_falls_back_to_clean(self):
        for setting, expected in (('verbatim', 'verbatim'), ('loud', 'clean')):
            with self.subTest(setting=setting):
                backend = self._backend({"cohere_transcribe_mode": setting})
                self._transcribe(backend)
                self.assertEqual(backend._cohere_processor.requests[0][1], expected)

    def test_long_audio_chunks_are_rejoined(self):
        backend = self._backend()
        self._transcribe(backend)

        self.assertEqual(backend._cohere_processor.decoded_chunks, [(0, None)])
        self.assertEqual(backend._cohere_model.generate_kwargs['input_features'], 'features')

    def test_other_sample_rates_are_resampled_to_16k(self):
        backend = self._backend()
        resampled = np.zeros(16000, dtype=np.float32)
        with mock.patch.object(backend, '_resample_audio', return_value=resampled) as resample:
            text, _ = self._transcribe(backend, sample_rate=48000)

        resample.assert_called_once()
        self.assertEqual(resample.call_args.args[0].shape, (48000,))
        self.assertEqual(resample.call_args.args[1:], (48000, 16000))
        self.assertEqual(text, "hello")
        self.assertEqual(backend._cohere_processor.requests[0][2], 16000)

    def test_unsupported_language_refuses_instead_of_failing_silently(self):
        backend = self._backend({"language": "sv"})
        text, notify = self._transcribe(backend)

        self.assertEqual(text, "")
        self.assertEqual(backend._cohere_processor.requests, [])
        self.assertEqual(notify.call_count, 1)
        self.assertIn("sv", notify.call_args.args[1])

    def test_unsupported_language_notifies_once_not_per_recording(self):
        backend = self._backend({"language": "sv"})
        self._transcribe(backend)
        _, notify = self._transcribe(backend)

        self.assertEqual(notify.call_count, 0)

    def test_initialize_ignores_secondary_language_without_a_shortcut(self):
        backend = self._backend({"secondary_language": "no"})
        reported = []
        backend._reject_language = lambda language, setting: reported.append((language, setting))

        with fake_modules():
            self.assertTrue(backend.initialize())

        self.assertEqual(reported, [])

    def test_initialize_reports_bad_languages_without_failing(self):
        backend = self._backend({
            "language": "sv",
            "secondary_language": "no",
            "secondary_shortcut": "SUPER+ALT+I",
        })
        reported = []
        backend._reject_language = lambda language, setting: reported.append((language, setting))

        with fake_modules():
            self.assertTrue(backend.initialize())

        self.assertEqual(reported, [("sv", "language"), ("no", "secondary_language")])
        self.assertTrue(backend.ready)


if __name__ == "__main__":
    unittest.main()
