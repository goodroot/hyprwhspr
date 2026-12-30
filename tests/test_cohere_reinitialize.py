import contextlib
import io
import os
import tempfile
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT / "lib" / "src"))

from backend_utils import COHERE_MODELS, COHERE_REQUIRED_FILES, resolve_cohere_model
from backends.cohere_backend import NEEDS_SETUP, CohereBackend, _cached_model_path, _cpu_threads
from service_log import log


class FakeConfig:
    def __init__(self, values=None):
        self.values = values or {}

    def get_setting(self, key, default=None):
        return self.values.get(key, default)


class FakeManager:
    def __init__(self, config):
        self.config = config
        self.current_model = "old-model"
        self.ready = True
        self._last_use_time = 0.0


class CohereCachedSnapshotTests(unittest.TestCase):
    def test_resolves_the_pinned_snapshot_without_the_hub(self):
        repo, revision = COHERE_MODELS['2.0-nano'][:2]
        with tempfile.TemporaryDirectory() as hub, \
                mock.patch.dict(os.environ, {'HF_HUB_CACHE': hub}):
            snapshot = Path(hub) / ('models--' + repo.replace('/', '--')) / 'snapshots' / revision
            snapshot.mkdir(parents=True)
            (snapshot / 'model.safetensors').touch()
            with self.assertRaises(FileNotFoundError):
                _cached_model_path('2.0-nano')  # weights alone are not a usable model
            for name in COHERE_REQUIRED_FILES:
                (snapshot / name).parent.mkdir(exist_ok=True)
                (snapshot / name).touch()
            (snapshot / 'chat_template.jinja').unlink()
            with self.assertRaises(FileNotFoundError):
                _cached_model_path('2.0-nano')  # the processor cannot transcribe without it
            (snapshot / 'chat_template.jinja').touch()
            with mock.patch.dict(sys.modules, {'huggingface_hub': None}):
                self.assertEqual(_cached_model_path('2.0-nano'), str(snapshot))


class ResolveCohereModelTests(unittest.TestCase):
    def test_table(self):
        big, small = 12 * 2**30, 4 * 2**30
        for args, expected in (
                (('2.0', 'cpu'), '2.0'),                 # explicit wins
                (('2.0-nano', 'cuda', True, big), '2.0-nano'),
                (('auto', 'cpu', True, big), '2.0-nano'),
                (('auto', 'auto', False, 0), '2.0-nano'),
                (('auto', 'cuda', True, small), '2.0-nano'),
                (('auto', 'cuda', True, big), '2.0'),
                (('auto', 'cuda', True, 5961 * 2**20), '2.0'),  # torch's view of a 6 GB card
                ((None, 'auto', True, big), '2.0'),
                (('03-2026', 'cuda', True, big), '2.0-nano')):  # unknown falls back
            with self.subTest(args=args):
                self.assertEqual(resolve_cohere_model(*args), expected)


class CohereModelPickTests(unittest.TestCase):
    def _initialize(self, values, cuda, vram=0, cached=('2.0-nano', '2.0')):
        torch = mock.MagicMock()
        torch.cuda.is_available.return_value = cuda
        torch.cuda.get_device_properties.return_value.total_memory = vram
        transformers = mock.MagicMock()
        backend = CohereBackend(FakeManager(FakeConfig(values)))

        def cached_path(model):
            if model not in cached:
                raise FileNotFoundError(model)
            return f'/cached/{model}'

        with mock.patch.dict(sys.modules, {'torch': torch, 'transformers': transformers}), \
                mock.patch('backends.cohere_backend._cached_model_path', side_effect=cached_path), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ok = backend.initialize()
        loader = transformers.AutoModelForSpeechSeq2Seq.from_pretrained
        return ok, backend, (loader.call_args.args[0] if loader.called else None)

    def test_auto_runs_nano_on_cpu_and_full_on_a_roomy_gpu(self):
        for cuda, vram, expected in ((False, 0, '2.0-nano'), (True, 4 * 2**30, '2.0-nano'),
                                     (True, 12 * 2**30, '2.0')):
            with self.subTest(cuda=cuda, vram=vram):
                ok, backend, path = self._initialize({}, cuda, vram)
                self.assertTrue(ok)
                self.assertEqual(path, f'/cached/{expected}')
                self.assertEqual(backend.current_model, COHERE_MODELS[expected][0])

    def test_cpu_device_setting_forces_nano_under_auto(self):
        ok, _, path = self._initialize({'cohere_transcribe_device': 'cpu'}, True, 24 * 2**30)
        self.assertTrue(ok)
        self.assertEqual(path, '/cached/2.0-nano')

    def test_auto_falls_back_to_the_cached_model(self):
        ok, backend, path = self._initialize({}, True, 24 * 2**30, cached=('2.0-nano',))
        self.assertTrue(ok)
        self.assertEqual(path, '/cached/2.0-nano')
        self.assertEqual(backend.current_model, COHERE_MODELS['2.0-nano'][0])

    def test_auto_never_steps_up_to_a_model_that_does_not_fit(self):
        for cuda, vram in ((False, 0), (True, 4 * 2**30)):
            with self.subTest(cuda=cuda):
                ok, backend, path = self._initialize({}, cuda, vram, cached=('2.0',))
                self.assertFalse(ok)
                self.assertIsNone(path)
                self.assertIn('Nano is not downloaded', backend.model_load_error)

    def test_cuda_setting_without_cuda_says_so(self):
        ok, backend, path = self._initialize({'cohere_transcribe_device': 'cuda'}, False)
        self.assertFalse(ok)
        self.assertIsNone(path)
        self.assertIn('No CUDA GPU', backend.model_load_error)

    def test_explicit_model_is_never_swapped(self):
        ok, backend, path = self._initialize({'cohere_transcribe_model': '2.0'}, False, cached=('2.0-nano',))
        self.assertFalse(ok)
        self.assertIsNone(path)
        self.assertIn('2.0 is not downloaded', backend.model_load_error)

    def test_nothing_cached_fails_without_loading(self):
        ok, backend, path = self._initialize({}, False, cached=())
        self.assertFalse(ok)
        self.assertIsNone(path)
        self.assertFalse(backend.is_loaded)
        self.assertIn('hyprwhspr model download', backend.model_load_error)

    def test_pre_transcribe_2_venv_points_to_setup(self):
        torch = mock.MagicMock()
        torch.cuda.is_available.return_value = False
        loader = mock.MagicMock()
        old = types.SimpleNamespace(__version__='5.3.0', AutoProcessor=loader,
                                    AutoModelForSpeechSeq2Seq=loader)
        backend = CohereBackend(FakeManager(FakeConfig({})))
        with mock.patch.dict(sys.modules, {'torch': torch, 'transformers': old}), \
                mock.patch('backends.cohere_backend._cached_model_path', return_value='/cached/2.0'), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertFalse(backend.initialize())
        self.assertEqual(backend.model_load_error, NEEDS_SETUP)
        loader.from_pretrained.assert_not_called()

    def test_successful_load_clears_an_earlier_failure(self):
        ok, backend, _ = self._initialize({}, False, cached=())
        self.assertFalse(ok)
        with mock.patch.dict(sys.modules, {'torch': mock.MagicMock(), 'transformers': mock.MagicMock()}), \
                mock.patch('backends.cohere_backend._cached_model_path', return_value='/cached/2.0-nano'), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(backend.reinitialize())
        self.assertIsNone(backend.model_load_error)


class CohereReinitializeTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch('backends.cohere_backend._cached_model_path', return_value='/cached/cohere')
        self.cached_path = patcher.start()
        self.addCleanup(patcher.stop)

    def test_loading_preserves_other_threads_output(self):
        for method in ('initialize', 'reinitialize'):
            with self.subTest(method=method):
                output, errors = io.StringIO(), io.StringIO()

                def loading():
                    print('noisy loader output')
                    print('noisy loader error', file=sys.stderr)

                    def control_thread():
                        log('Recording blocked: model is still initializing')
                        print('other thread error', file=sys.stderr, flush=True)

                    thread = threading.Thread(target=control_thread)
                    thread.start()
                    thread.join(timeout=2)
                    self.assertFalse(thread.is_alive())

                torch, transformers, _, _ = self._modules(False, [], before_processor=loading)
                with mock.patch.dict(sys.modules, {'torch': torch, 'transformers': transformers}), \
                        mock.patch('backends.cohere_backend.release_memory'), \
                        contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                    self.assertTrue(getattr(self._backend('cpu'), method)())
                    for loader in (transformers.AutoProcessor, transformers.AutoModelForSpeechSeq2Seq):
                        self.assertEqual(loader.from_pretrained.call_args.args[0], '/cached/cohere')
                        self.assertTrue(loader.from_pretrained.call_args.kwargs['local_files_only'])
                    self.assertIs(sys.stdout, output)
                    self.assertIs(sys.stderr, errors)
                self.assertIn('Recording blocked: model is still initializing', output.getvalue())
                self.assertIn('other thread error', errors.getvalue())
                self.assertNotIn('noisy loader', output.getvalue() + errors.getvalue())

    def test_missing_snapshot_fails_without_fetching_or_loading(self):
        for method in ('initialize', 'reinitialize'):
            with self.subTest(method=method):
                self.cached_path.side_effect = FileNotFoundError('No cached snapshot')
                torch, transformers, _, _ = self._modules(False, [])
                with mock.patch.dict(sys.modules, {'torch': torch, 'transformers': transformers}), \
                        mock.patch('backends.cohere_backend.release_memory'), \
                        contextlib.redirect_stderr(io.StringIO()):
                    self.assertFalse(getattr(self._backend('cpu'), method)())
                transformers.AutoProcessor.from_pretrained.assert_not_called()
                transformers.AutoModelForSpeechSeq2Seq.from_pretrained.assert_not_called()

    def _modules(self, cuda_available, events, load_model=None,
                 before_processor=None, before_model=None):
        torch = mock.MagicMock()
        torch.cuda.is_available.return_value = cuda_available
        torch.bfloat16 = "bfloat16"
        torch.float32 = "float32"
        torch.cuda.empty_cache.side_effect = lambda: events.append("empty_cache")

        processor = object()
        model = mock.MagicMock()
        model.to.side_effect = lambda device: events.append("move_model") or model
        transformers = mock.MagicMock()
        transformers.AutoProcessor.from_pretrained.side_effect = (
            lambda *args, **kwargs: (before_processor() if before_processor else None)
            or events.append("load_processor") or processor
        )
        if load_model is None:
            transformers.AutoModelForSpeechSeq2Seq.from_pretrained.side_effect = (
                lambda *args, **kwargs: (before_model() if before_model else None)
                or events.append("load_model") or model
            )
        else:
            transformers.AutoModelForSpeechSeq2Seq.from_pretrained.side_effect = load_model
        return torch, transformers, processor, model

    def _backend(self, device="auto"):
        backend = CohereBackend(FakeManager(FakeConfig({
            "cohere_transcribe_device": device,
        })))
        backend._cohere_model = object()
        backend._cohere_processor = object()
        return backend

    def test_cuda_releases_old_model_and_clears_cache_before_loading(self):
        backend = self._backend()
        events = []
        original_unload = backend.unload

        def unload():
            original_unload()
            events.append("unload")

        backend.unload = unload
        def assert_unloaded():
            self.assertIsNone(backend._cohere_model)
            self.assertIsNone(backend._cohere_processor)

        def assert_model_unloaded():
            self.assertIsNone(backend._cohere_model)

        torch, transformers, processor, model = self._modules(
            True, events, before_processor=assert_unloaded,
            before_model=assert_model_unloaded,
        )
        with mock.patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
                mock.patch("gc.collect", side_effect=lambda: events.append("collect")):
            self.assertTrue(backend.reinitialize())

        self.assertEqual(events, ["unload", "collect", "empty_cache", "load_processor", "load_model", "move_model"])
        self.assertIs(backend._cohere_processor, processor)
        self.assertIs(backend._cohere_model, model)

    def test_cpu_reinitialize_collects_without_cuda_cache_clear(self):
        backend = self._backend(device="cpu")
        events = []
        torch, transformers, _, _ = self._modules(False, events)
        with mock.patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
                mock.patch("gc.collect", side_effect=lambda: events.append("collect")):
            self.assertTrue(backend.reinitialize())

        self.assertEqual(events, ["collect", "load_processor", "load_model", "move_model"])
        torch.cuda.empty_cache.assert_not_called()

    def test_cpu_uses_bfloat16_only_where_it_is_native(self):
        def missing(torch):
            del torch.cpu._is_avx512_bf16_supported

        def answers(**result):
            return lambda torch: torch.cpu._is_avx512_bf16_supported.configure_mock(**result)

        for name, cpu, setting, expected in (
            ("native", answers(return_value=True), "bfloat16", "bfloat16"),
            ("native, float16 setting", answers(return_value=True), "float16", "bfloat16"),
            ("native, forced float32", answers(return_value=True), "float32", "float32"),
            ("not native", answers(return_value=False), "bfloat16", "float32"),
            ("check raises", answers(side_effect=RuntimeError("no cpuinfo")), "bfloat16", "float32"),
            ("check removed from torch", missing, "bfloat16", "float32"),
        ):
            with self.subTest(name):
                torch, _, _, _ = self._modules(False, [])
                cpu(torch)
                backend = CohereBackend(FakeManager(FakeConfig({
                    "cohere_transcribe_device": "cpu", "cohere_transcribe_dtype": setting,
                })))
                self.assertEqual(backend._device(torch), ("cpu", expected))

    def test_cuda_dtype_ignores_the_cpu(self):
        for setting, expected in (("bfloat16", "bfloat16"), ("float32", "float32")):
            with self.subTest(setting):
                torch, _, _, _ = self._modules(True, [])
                torch.cpu._is_avx512_bf16_supported.return_value = False
                backend = CohereBackend(FakeManager(FakeConfig({"cohere_transcribe_dtype": setting})))
                self.assertEqual(backend._device(torch), ("cuda", expected))

    def test_threads_setting_applies_on_cpu_only(self):
        for device, cuda in (("cpu", False), ("cuda", True)):
            with self.subTest(device=device):
                backend = CohereBackend(FakeManager(FakeConfig({
                    "cohere_transcribe_device": device, "threads": 6,
                })))
                torch, transformers, _, _ = self._modules(cuda, [])
                with mock.patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
                        mock.patch("backends.cohere_backend._cpu_threads", side_effect=lambda wanted: wanted), \
                        contextlib.redirect_stdout(io.StringIO()):
                    self.assertTrue(backend.initialize())
                if device == "cpu":
                    torch.set_num_threads.assert_called_once_with(6)
                else:
                    torch.set_num_threads.assert_not_called()

    def test_threads_never_pass_the_real_cores(self):
        # Four cores, two logical CPUs each: 0 and 4 share the first core.
        def siblings(path):
            cpu = int(path.parts[5].removeprefix("cpu")) % 4
            return f"{cpu},{cpu + 4}\n"

        with mock.patch("os.sched_getaffinity", return_value=set(range(8))):
            with mock.patch.object(Path, "read_text", siblings):
                self.assertEqual([_cpu_threads(n) for n in (2, 4, 8)], [2, 4, 4])
            with mock.patch.object(Path, "read_text", side_effect=FileNotFoundError):
                self.assertEqual(_cpu_threads(8), 8)

    def test_sleep_reloads_unless_the_model_is_on_cpu(self):
        backend = self._backend()
        for kind, expected in (("cpu", False), ("cuda", True)):
            backend._cohere_model = mock.Mock(device=mock.Mock(type=kind))
            self.assertIs(backend.reinit_after_sleep, expected)
        backend._cohere_model = None
        self.assertTrue(backend.reinit_after_sleep)

    def test_failed_reload_leaves_old_model_released_and_returns_false(self):
        backend = self._backend()
        events = []

        def fail_load(*args, **kwargs):
            events.append("load_model")
            raise RuntimeError("load failed")

        torch, transformers, _, _ = self._modules(True, events, load_model=fail_load)
        with mock.patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
                mock.patch("gc.collect", side_effect=lambda: events.append("collect")):
            self.assertFalse(backend.reinitialize())

        self.assertEqual(events, ["collect", "empty_cache", "load_processor", "load_model"])
        self.assertIsNone(backend._cohere_model)
        self.assertIsNone(backend._cohere_processor)
        self.assertFalse(backend.is_loaded)


if __name__ == "__main__":
    unittest.main()
