"""Model publication and legacy corruption regressions; no network or native code."""
import hashlib
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib' / 'src'))
import backend_installer as installer
import whisper_models


class ModelDownloadSafetyTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.payload = b'verified model'
        self.metadata = (len(self.payload), hashlib.sha256(self.payload).hexdigest())
        for name in ('PYWHISPERCPP_MODELS_DIR', 'QWEN3_ASR_MODELS_DIR'):
            self.stack.enter_context(mock.patch.object(installer, name, self.root))
        self.stack.enter_context(mock.patch.dict(whisper_models.WHISPER_MODELS,
                                                {'base': self.metadata, 'large': self.metadata}))
        self.stack.enter_context(mock.patch.object(installer, 'VAD_MODEL_METADATA', self.metadata))
        self.stack.enter_context(mock.patch.object(installer, 'get_state', return_value=None))
        self.state = self.stack.enter_context(mock.patch.object(installer, 'set_state'))
        self.stack.enter_context(mock.patch('managed_install.record_ownership', return_value=True))
        self.retrieve = self.stack.enter_context(mock.patch.object(installer, '_stream_model'))
        self.stack.enter_context(mock.patch.object(installer, '_verified_models', set()))

    def test_old_partial_above_previous_size_floor_is_invalid(self):
        path = self.root / 'ggml-small.en.bin'
        with path.open('wb') as f:
            f.truncate(30_000_000)
        self.assertFalse(installer.check_model_validity(path))

    def test_official_hash_overrides_a_saved_hash_of_corrupt_bytes(self):
        path = self.root / 'ggml-base.bin'
        bad = b'x' * len(self.payload)
        path.write_bytes(bad)
        with mock.patch.object(installer, 'get_state', return_value=hashlib.sha256(bad).hexdigest()):
            self.assertFalse(installer.check_model_validity(path))

    def test_repeated_loads_hash_a_pinned_model_once(self):
        path = self.root / 'ggml-base.bin'
        path.write_bytes(self.payload)
        with mock.patch.object(installer, 'compute_file_hash', wraps=installer.compute_file_hash) as digest:
            for _ in range(3):
                self.assertTrue(installer.check_model_validity(path))
        self.assertEqual(digest.call_count, 1)

    def test_recorded_digest_skips_hashing(self):
        path = self.root / 'ggml-base.bin'
        path.write_bytes(self.payload)
        with mock.patch.object(installer, 'get_state', return_value=self.metadata[1]), \
             mock.patch.object(installer, 'compute_file_hash') as digest:
            self.assertTrue(installer.check_model_validity(path))
        digest.assert_not_called()

    def test_replaced_file_is_hashed_again(self):
        path = self.root / 'ggml-base.bin'
        path.write_bytes(self.payload)
        self.assertTrue(installer.check_model_validity(path))
        path.unlink()
        path.write_bytes(b'x' * len(self.payload))
        self.assertFalse(installer.check_model_validity(path))

    def test_custom_hash_mismatch_does_not_fall_back_to_size(self):
        path = self.root / 'ggml-custom.bin'
        with path.open('wb') as f:
            f.truncate(30_000_000)
        with mock.patch.object(installer, 'get_state', return_value='wrong'):
            self.assertFalse(installer.check_model_validity(path))

    def test_invalid_download_preserves_existing_file_and_state(self):
        path = self.root / 'ggml-base.bin'
        path.write_bytes(b'old')
        self.retrieve.side_effect = lambda url, dest, *args: dest.write_bytes(b'x' * len(self.payload))
        self.assertFalse(installer.download_pywhispercpp_model('base'))
        self.assertEqual(path.read_bytes(), b'old')
        self.assertEqual(list(self.root.iterdir()), [path])
        self.state.assert_not_called()

    def test_large_alias_downloads_pinned_large_v3(self):
        self.retrieve.side_effect = lambda url, dest, *args: dest.write_bytes(self.payload)
        self.assertTrue(installer.download_pywhispercpp_model('large'))
        url = self.retrieve.call_args.args[0]
        self.assertIn(whisper_models.WHISPER_MODEL_REVISION, url)
        self.assertTrue(url.endswith('/ggml-large-v3.bin'))
        self.assertEqual((self.root / 'ggml-large.bin').read_bytes(), self.payload)

    def test_unsupported_name_does_not_write_or_download(self):
        self.assertFalse(installer.download_pywhispercpp_model('../bad'))
        self.retrieve.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_vad_overlapping_downloads_publish_only_complete_files(self):
        final = self.root / installer.VAD_MODEL_FILENAME
        paths = []
        def download(url, dest, *args):
            paths.append(dest)
            dest.write_bytes(b'partial')
            if len(paths) == 1:
                self.assertFalse(final.exists())
                self.assertTrue(installer.download_vad_model())
            dest.write_bytes(self.payload)
        self.retrieve.side_effect = download
        self.assertTrue(installer.download_vad_model())
        self.assertNotEqual(*paths)
        self.assertEqual(final.read_bytes(), self.payload)
        self.assertEqual(list(self.root.iterdir()), [final])

    def test_vad_failure_and_cancellation_clean_up(self):
        for error in (OSError('network'), KeyboardInterrupt()):
            with self.subTest(error=type(error)):
                def download(url, dest, *args):
                    dest.write_bytes(b'partial')
                    raise error
                self.retrieve.side_effect = download
                if isinstance(error, KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        installer.download_vad_model()
                else:
                    self.assertFalse(installer.download_vad_model())
                self.assertEqual(list(self.root.iterdir()), [])

    def test_vad_legacy_corruption_is_replaced(self):
        final = self.root / installer.VAD_MODEL_FILENAME
        final.write_bytes(b'x' * 600_000)
        self.retrieve.side_effect = lambda url, dest, *args: dest.write_bytes(self.payload)
        self.assertTrue(installer.download_vad_model())
        self.assertEqual(final.read_bytes(), self.payload)

    def _qwen(self):
        metadata = {'repo': 'test/models', 'revision': 'pinned',
                    'decoder': ('decoder.gguf', *self.metadata),
                    'projector': ('projector.gguf', *self.metadata)}
        self.stack.enter_context(mock.patch.dict(installer.QWEN3_ASR_MODELS, {'test': metadata}))

    def test_qwen_overlapping_downloads_keep_their_own_staging_files(self):
        self._qwen()
        paths = []
        def download(url, dest, *args):
            paths.append(dest)
            dest.write_bytes(b'partial')
            if len(paths) == 1:
                self.assertTrue(installer.download_qwen3_asr_model('test'))
                self.assertEqual(dest.read_bytes(), b'partial')
            dest.write_bytes(self.payload)
        self.retrieve.side_effect = download
        self.assertTrue(installer.download_qwen3_asr_model('test'))
        self.assertEqual(len(set(paths)), len(paths))
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ['decoder.gguf', 'projector.gguf'])

    def test_qwen_cancellation_cleans_own_partial(self):
        self._qwen()
        other = self.root / '.other.partial'
        other.write_bytes(b'other download')
        def download(url, dest, *args):
            dest.write_bytes(b'partial')
            raise KeyboardInterrupt
        self.retrieve.side_effect = download
        with self.assertRaises(KeyboardInterrupt):
            installer.download_qwen3_asr_model('test')
        self.assertEqual(list(self.root.iterdir()), [other])


class _Response:
    def __init__(self, body=b'', error=None):
        self.body, self.error, self.requested = body, error, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n):
        self.requested.append(n)
        if self.error and not self.body:
            raise self.error
        block, self.body = self.body[:n], self.body[n:]
        return block


class StreamedModelDownloadTests(unittest.TestCase):
    """Real _stream_model against a fake response; the network is never touched."""

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.payload = b'verified model bytes'
        self.metadata = (len(self.payload), hashlib.sha256(self.payload).hexdigest())
        self.stack.enter_context(mock.patch.object(installer, 'PYWHISPERCPP_MODELS_DIR', self.root))
        self.stack.enter_context(mock.patch.dict(whisper_models.WHISPER_MODELS, {'base': self.metadata}))
        self.stack.enter_context(mock.patch.object(installer, 'get_state', return_value=None))
        self.stack.enter_context(mock.patch.object(installer, 'set_state'))
        self.stack.enter_context(mock.patch('managed_install.record_ownership', return_value=True))
        self.stack.enter_context(mock.patch.object(installer, '_verified_models', set()))
        self.stack.enter_context(mock.patch.object(installer, '_DOWNLOAD_CHUNK', 4))
        self.urlopen = self.stack.enter_context(mock.patch.object(installer.urllib.request, 'urlopen'))
        self.out = []
        self.stack.enter_context(mock.patch.object(
            installer.OutputController, 'write', side_effect=lambda m, *a, **k: self.out.append(m)))

    def download(self, response):
        self.response = response
        self.urlopen.side_effect = None
        self.urlopen.return_value = response
        return installer.download_pywhispercpp_model('base')

    def text(self):
        return ''.join(self.out)

    def test_complete_download_is_verified_before_it_is_announced(self):
        self.assertTrue(self.download(_Response(self.payload)))
        self.assertEqual(self.urlopen.call_args.kwargs['timeout'], installer.MODEL_DOWNLOAD_TIMEOUT)
        self.assertEqual((self.root / 'ggml-base.bin').read_bytes(), self.payload)
        text = self.text()
        self.assertLess(text.index('Verifying model integrity'), text.index('model ready: base'))
        self.assertIn(f'{len(self.payload) * 100 // len(self.payload)}%', text)

    def test_existing_model_check_says_it_is_verifying(self):
        (self.root / 'ggml-base.bin').write_bytes(self.payload)
        self.assertTrue(installer.download_pywhispercpp_model('base'))
        self.urlopen.assert_not_called()
        text = self.text()
        self.assertLess(text.index('Verifying model integrity'), text.index('model present: base'))

    def test_failures_keep_the_existing_file_and_leave_no_staging_file(self):
        cases = {
            'truncated': (_Response(self.payload[:-3]), 'ended early'),
            'oversized': (_Response(self.payload + b'extra'), 'more data'),
            'stalled': (_Response(self.payload[:4], error=TimeoutError('timed out')), '60 seconds'),
            'mismatch': (_Response(b'x' * len(self.payload)), 'checksum does not match'),
        }
        existing = self.root / 'ggml-base.bin'
        for name, (response, reason) in cases.items():
            with self.subTest(name):
                existing.write_bytes(b'old')
                self.out.clear()
                self.assertFalse(self.download(response))
                self.assertEqual(existing.read_bytes(), b'old')
                self.assertEqual(list(self.root.iterdir()), [existing])
                self.assertIn(reason, self.text())
                self.assertIn('Retry with: hyprwhspr model download base', self.text())

    def test_oversized_body_is_never_read_past_one_extra_byte(self):
        response = _Response(self.payload + b'x' * 1000)
        self.assertFalse(self.download(response))
        self.assertLessEqual(sum(response.requested), len(self.payload) + 1)

    def test_connect_timeout_is_reported_as_a_stall(self):
        import urllib.error
        self.urlopen.side_effect = urllib.error.URLError(TimeoutError('timed out'))
        self.assertFalse(installer.download_pywhispercpp_model('base'))
        self.assertIn('no data arrived for 60 seconds', self.text())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cancellation_removes_the_staging_file(self):
        with self.assertRaises(KeyboardInterrupt):
            self.download(_Response(self.payload[:4], error=KeyboardInterrupt()))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_quiet_mode_hides_verification_and_progress(self):
        self.stack.enter_context(mock.patch.object(
            installer.OutputController, 'write', side_effect=installer.OutputController.write))
        previous = installer.OutputController.get_verbosity()
        self.addCleanup(installer.OutputController.set_verbosity, previous)
        installer.OutputController.set_verbosity(installer.VerbosityLevel.QUIET)
        import io, contextlib
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertTrue(self.download(_Response(self.payload)))
        self.assertEqual(buffer.getvalue(), '')

    def test_vad_and_qwen_stream_with_the_pinned_size(self):
        with mock.patch.object(installer, '_stream_model') as stream:
            stream.side_effect = lambda url, dest, size, label: dest.write_bytes(b'x' * size)
            with mock.patch.object(installer, 'VAD_MODEL_METADATA', self.metadata):
                self.assertFalse(installer.download_vad_model())
            self.assertEqual(stream.call_args.args[2], len(self.payload))
        self.assertIn('checksum does not match', self.text())
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
