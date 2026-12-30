"""pywhispercpp loads the installed model file, never a name it would download."""
import os
import sys
import hashlib
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib" / "src"))

import whisper_models
from backends import pywhispercpp_backend  # noqa: E402
from backends.pywhispercpp_backend import PywhispercppBackend  # noqa: E402
from tests.text_injector_helpers import ConfigStub  # noqa: E402


def _manager(settings):
    return types.SimpleNamespace(config=ConfigStub(settings), ready=False, current_model=None)


class PywhispercppModelFileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.models = Path(tmp.name)
        patcher = mock.patch.object(pywhispercpp_backend, 'PYWHISPERCPP_MODELS_DIR', self.models)
        patcher.start()
        self.addCleanup(patcher.stop)
        metadata = (1, hashlib.sha256(b'x').hexdigest())
        patcher = mock.patch.dict(whisper_models.WHISPER_MODELS,
                                  {'base': metadata, 'base.en': metadata})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.settings = {'language': 'en'}
        self.backend = PywhispercppBackend(_manager(self.settings))

    def _model_arg(self, model_name):
        model = mock.Mock()
        fake = types.ModuleType('pywhispercpp.model')
        fake.Model = model
        with mock.patch.dict(sys.modules, {'pywhispercpp': types.ModuleType('pywhispercpp'),
                                           'pywhispercpp.model': fake}):
            with mock.patch.object(pywhispercpp_backend, 'log'):
                self.backend._create_pywhisper_model(model_name, 4)
        return model.call_args.kwargs['model']

    def test_english_only_install_loads_that_file_for_english(self):
        # A bare name makes pywhispercpp download the multilingual model it can't find.
        english = self.models / 'ggml-base.en.bin'
        english.write_bytes(b'x')
        self.assertEqual(self._model_arg('base'), str(english))

    def _idle_reload(self, kinds, names=('libggml-base.so.0', 'libggml.so.0', 'libggml-cpu.so.0')):
        maps = ''.join(f'7f00-7f01 r-xp 00000000 08:01 42    /venv/my libs/{n}\n' for n in names)
        ggml = mock.Mock()
        ggml.ggml_backend_dev_count.return_value = len(kinds)
        ggml.ggml_backend_dev_get.side_effect = lambda i: i
        ggml.ggml_backend_dev_type.side_effect = lambda i: kinds[i]
        with mock.patch.object(pywhispercpp_backend, 'open', mock.mock_open(read_data=maps), create=True), \
                mock.patch.object(pywhispercpp_backend.ctypes, 'CDLL', return_value=ggml) as load:
            result = self.backend.reinit_after_sleep
        return result, [call.args[0] for call in load.call_args_list]

    def test_long_idle_reloads_unless_ggml_has_only_the_cpu(self):
        self.backend._pywhisper_model = object()
        self.assertEqual(self._idle_reload([0]), (False, ['/venv/my libs/libggml.so.0']))
        # The copy that is loaded, under the name auditwheel gives it
        self.assertEqual(self._idle_reload([0], ['libggml-base-f1e727d3.so.0', 'libggml-860a76b2.so.0.13.1']),
                         (False, ['/venv/my libs/libggml-860a76b2.so.0.13.1']))
        for kinds in ([1, 0], [0, 2], []):  # GPU, integrated GPU, nothing reported
            with self.subTest(kinds=kinds):
                self.assertTrue(self._idle_reload(kinds)[0])
        self.assertTrue(self.backend.reinit_on_resume)

    def test_long_idle_reloads_when_the_device_is_unknown_or_nothing_is_loaded(self):
        self.assertEqual(self._idle_reload([0]), (True, []))  # no model
        self.backend._pywhisper_model = object()
        self.assertEqual(self._idle_reload([0], ['libwhisper.so.1']), (True, []))
        with mock.patch.object(pywhispercpp_backend, 'open', side_effect=OSError, create=True):
            self.assertTrue(self.backend.reinit_after_sleep)

    def test_a_mapped_path_that_is_not_utf8_cannot_stop_a_dictation(self):
        self.backend._pywhisper_model = object()
        maps = self.models / 'maps'
        maps.write_bytes(b'7f00-7f01 r-xp 00000000 08:01 42    /home/ren\xe9/libggml.so.0\n')
        real_open = open
        ggml = mock.Mock()
        ggml.ggml_backend_dev_count.return_value = 1
        ggml.ggml_backend_dev_type.return_value = 0
        with mock.patch.object(pywhispercpp_backend, 'open', create=True,
                               side_effect=lambda _path, **kw: real_open(maps, **kw)), \
                mock.patch.object(pywhispercpp_backend.ctypes, 'CDLL', return_value=ggml) as load:
            self.assertFalse(self.backend.reinit_after_sleep)
        self.assertEqual(os.fsencode(load.call_args.args[0]), b'/home/ren\xe9/libggml.so.0')

    def test_nix_reports_packaged_cpu_without_probing_host_gpu(self):
        with mock.patch.dict('os.environ', {'HYPRWHSPR_INSTALL_METHOD': 'nix'}), \
                mock.patch('subprocess.run', side_effect=AssertionError('must not probe host packages')):
            self.assertEqual(self.backend._detect_gpu_backend(), 'CPU')

    def test_other_languages_never_get_the_english_only_file(self):
        # .en models force English: German or auto-detect still needs the download.
        (self.models / 'ggml-base.en.bin').write_bytes(b'x')
        for language in ('de', None):
            with self.subTest(language=language):
                self.settings['language'] = language
                with self.assertRaises(FileNotFoundError):
                    self._model_arg('base')

    def test_truncated_multilingual_file_does_not_hide_a_valid_english_one(self):
        (self.models / 'ggml-base.bin').write_bytes(b'bad')
        (self.models / 'ggml-base.en.bin').write_bytes(b'x')
        self.assertTrue(self.backend._validate_model_file('base'))
        self.assertEqual(self._model_arg('base'), str(self.models / 'ggml-base.en.bin'))

    def test_multilingual_file_wins_when_both_exist(self):
        (self.models / 'ggml-base.en.bin').write_bytes(b'x')
        multilingual = self.models / 'ggml-base.bin'
        multilingual.write_bytes(b'x')
        self.assertEqual(self._model_arg('base'), str(multilingual))

    def test_missing_and_corrupt_models_explain_the_repair_and_clear_after_fix(self):
        with self.assertRaises(FileNotFoundError):
            self.backend._model_arg('base')
        self.assertIn('not downloaded yet', self.backend.model_load_error)
        self.assertIn('hyprwhspr model download base', self.backend.model_load_error)
        path = self.models / 'ggml-base.bin'
        path.write_bytes(b'bad')
        with self.assertRaises(FileNotFoundError):
            self.backend._model_arg('base')
        self.assertIn('damaged or incomplete', self.backend.model_load_error)
        path.write_bytes(b'x')
        self.assertEqual(self.backend._model_arg('base'), str(path))
        self.assertIsNone(self.backend.model_load_error)

    def test_missing_model_is_refused_before_loading(self):
        with mock.patch.object(pywhispercpp_backend, 'log'), \
                mock.patch.object(self.backend, '_create_pywhisper_model') as create:
            self.assertFalse(self.backend.initialize())
        create.assert_not_called()


if __name__ == '__main__':
    unittest.main()
