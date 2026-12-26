"""Nix starting configuration and downloads, without host state or model weights."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'lib' / 'src'))
import backend_installer
import config_manager
from cli import models
from installation import nix_command_error
from backend_utils import COHERE_MODELS, COHERE_REQUIRED_FILES, cohere_model_cached
from backends.cohere_backend import CohereBackend


class NixCohereTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp)
        self.path = self.root / 'config.json'
        self.enterContext(mock.patch.dict(os.environ, {
            'HYPRWHSPR_INSTALL_METHOD': 'nix',
            'HYPRWHSPR_NIX_BACKENDS': 'cpu,pywhispercpp,cohere-transcribe',
            'HYPRWHSPR_BACKEND_ENV': str(self.root / 'python'),
            'HF_HUB_CACHE': str(self.root / 'cache'),
        }))
        self.enterContext(mock.patch.object(config_manager, 'CONFIG_DIR', self.root))
        self.enterContext(mock.patch.object(config_manager, 'CONFIG_FILE', self.path))
        self.enterContext(mock.patch('managed_install.record_ownership'))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def config(self):
        return config_manager.ConfigManager(verbose=False)

    def test_new_config_explicitly_saves_nano_cpu(self):
        self.config()
        saved = json.loads(self.path.read_text())
        for key, value in [('transcription_backend', 'cohere-transcribe'),
                           ('cohere_transcribe_model', '2.0-nano'),
                           ('cohere_transcribe_device', 'cpu')]:
            self.assertEqual(saved[key], value)

    def test_new_config_on_the_cuda_package_leaves_model_and_device_auto(self):
        with mock.patch.dict(os.environ, {'HYPRWHSPR_NIX_CUDA': '1'}):
            config = self.config()
        self.assertEqual(config.get_setting('transcription_backend'), 'cohere-transcribe')
        self.assertEqual(config.get_setting('cohere_transcribe_model'), 'auto')
        self.assertEqual(config.get_setting('cohere_transcribe_device'), 'auto')

    def test_existing_sparse_and_explicit_configs_are_unchanged(self):
        for settings in ({}, {'language': 'fr'},
                         {'transcription_backend': 'cpu', 'model': 'small'},
                         {'transcription_backend': 'cohere-transcribe',
                          'cohere_transcribe_model': '2.0', 'cohere_transcribe_device': 'cpu'},
                         {'transcription_backend': 'qwen3-asr'}):
            with self.subTest(settings=settings):
                raw = json.dumps(settings)
                self.path.write_text(raw)
                config = self.config()
                self.assertEqual(config.get_setting('transcription_backend'),
                                 settings.get('transcription_backend', 'pywhispercpp'))
                self.assertEqual(self.path.read_text(), raw)

    def test_other_installations_keep_shared_defaults(self):
        for method, backends in [('pip', 'cpu,pywhispercpp,cohere-transcribe'),
                                 ('nix', 'cpu,pywhispercpp'), ('nix', '')]:
            with self.subTest(method=method, backends=backends), mock.patch.dict(os.environ, {
                    'HYPRWHSPR_INSTALL_METHOD': method, 'HYPRWHSPR_NIX_BACKENDS': backends}):
                self.path.unlink(missing_ok=True)
                config = self.config()
                self.assertEqual(config.get_setting('transcription_backend'), 'pywhispercpp')
                self.assertEqual(config.get_setting('cohere_transcribe_model'), 'auto')

    def test_packaged_download_retries_and_reuses_pinned_cache_without_selection_change(self):
        python = self.root / 'python/bin/python'
        python.parent.mkdir(parents=True)
        python.touch()
        config = self.config()
        saved = self.path.read_bytes()
        attempts = []

        def snapshot(repo, revision, ignore_patterns):
            self.assertEqual((repo, revision), COHERE_MODELS['2.0'][:2])
            self.assertIn('tests/*', ignore_patterns)
            cache = self.root / 'cache' / ('models--' + repo.replace('/', '--'))
            cache.mkdir(parents=True, exist_ok=True)
            partial = cache / 'partial'
            if not attempts:
                partial.touch()
                attempts.append(False)
                raise OSError('interrupted transfer')
            self.assertTrue(partial.exists())
            target = cache / 'snapshots' / revision
            target.mkdir(parents=True, exist_ok=True)
            for name in COHERE_REQUIRED_FILES:
                (target / name).parent.mkdir(exist_ok=True)
                (target / name).touch()
            attempts.append(True)

        def run(command, **kwargs):
            self.assertEqual(command[:2], [str(python), '-c'])
            self.assertNotIn('timeout', kwargs)
            with mock.patch.dict(os.environ, kwargs['env']), mock.patch.dict(sys.modules, {
                    'huggingface_hub': types.SimpleNamespace(snapshot_download=snapshot)}):
                exec(command[2], {})

        with mock.patch.object(backend_installer, 'run_command', side_effect=run), \
                mock.patch.object(models, '_download_cohere', backend_installer.download_cohere_transcribe_model), \
                mock.patch.object(models, 'set_install_state'):
            self.assertFalse(models.download_cohere_transcribe_model('2.0', config))
            self.assertTrue(models.download_cohere_transcribe_model('2.0', config))
            self.assertTrue(cohere_model_cached('2.0'))
            with mock.patch.object(models, '_download_cohere') as download:
                self.assertTrue(models.ensure_cohere_model('2.0', config))
                download.assert_not_called()
        self.assertEqual(self.path.read_bytes(), saved)

    def test_auto_picks_nano_on_nix_despite_an_nvidia_gpu(self):
        config = self.config()
        config.set_setting('cohere_transcribe_model', 'auto')
        config.set_setting('cohere_transcribe_device', 'auto')
        with mock.patch.object(backend_installer, 'gpu_memory_bytes', return_value=24 * 2**30) as probe:
            self.assertEqual(backend_installer.choose_cohere_model(config),
                             ('2.0-nano', 'Nix package runs on CPU'))
        probe.assert_not_called()

    def test_auto_follows_the_gpu_on_the_nix_cuda_package(self):
        config = self.config()
        config.set_setting('cohere_transcribe_model', 'auto')
        config.set_setting('cohere_transcribe_device', 'auto')
        with mock.patch.dict(os.environ, {'HYPRWHSPR_NIX_CUDA': '1'}):
            for vram, expected in ((24 * 2**30, ('2.0', '24 GB NVIDIA GPU')),
                                   (4 * 2**30, ('2.0-nano', '4 GB NVIDIA GPU')),
                                   (0, ('2.0-nano', 'no NVIDIA GPU'))):
                with mock.patch.object(backend_installer, 'gpu_memory_bytes', return_value=vram):
                    self.assertEqual(backend_installer.choose_cohere_model(config), expected)

    def test_missing_packaged_python_suggests_rebuild(self):
        ok, message = backend_installer.download_cohere_transcribe_model('2.0-nano')
        self.assertFalse(ok)
        self.assertIn('Rebuild', message)
        self.assertNotIn('setup', message)

    def test_download_missing_hub_suggests_rebuild(self):
        python = self.root / 'python/bin/python'
        python.parent.mkdir(parents=True)
        python.touch()

        def run(command, **kwargs):
            Path(kwargs['env']['HYPRWHSPR_DOWNLOAD_DIAGNOSTIC']).write_text(
                "ModuleNotFoundError: No module named 'huggingface_hub'")
            raise RuntimeError('child failed')

        with mock.patch.object(backend_installer, 'run_command', side_effect=run):
            ok, message = backend_installer.download_cohere_transcribe_model('2.0-nano')
        self.assertFalse(ok)
        self.assertIn('Rebuild', message)
        self.assertIn('huggingface_hub', message)
        self.assertNotIn('setup', message)

    def test_missing_and_outdated_dependencies_suggest_rebuild(self):
        manager = types.SimpleNamespace(config=self.config())
        for transformers in (None, types.SimpleNamespace(
                __version__='old', AutoProcessor=mock.Mock(), AutoModelForSpeechSeq2Seq=mock.Mock())):
            backend = CohereBackend(manager)
            with mock.patch.dict(sys.modules, {'torch': mock.Mock(), 'transformers': transformers}):
                self.assertFalse(backend.initialize())
            self.assertIn('Rebuild', backend.model_load_error)
            self.assertNotIn('setup', backend.model_load_error)

    def test_missing_weights_suggest_download(self):
        backend = CohereBackend(types.SimpleNamespace(config=self.config()))
        with self.assertRaises(FileNotFoundError):
            backend._pick_model(mock.Mock(), 'cpu')
        self.assertIn('hyprwhspr model download', backend.model_load_error)
        self.assertNotIn('setup', backend.model_load_error)

    def test_status_names_the_shipped_backends(self):
        from installation import nix_summary
        self.assertEqual(nix_summary(), 'Nix-managed (Whisper.cpp CPU, Cohere Transcribe)')
        with mock.patch.dict(os.environ, {'HYPRWHSPR_NIX_BACKENDS': 'cpu,pywhispercpp,cohere-transcribe,qwen3-asr'}):
            self.assertEqual(nix_summary(), 'Nix-managed (Whisper.cpp CPU, Cohere Transcribe, Qwen3-ASR)')
        with mock.patch.dict(os.environ, {'HYPRWHSPR_NIX_CUDA': '1'}):
            self.assertEqual(nix_summary(), 'Nix-managed (Whisper.cpp CPU, Cohere Transcribe, CUDA)')

    def test_setup_guidance_follows_configured_model(self):
        guidance = nix_command_error(argparse.Namespace(command='setup'))
        self.assertIn('hyprwhspr model download', guidance)
        self.assertNotIn('download base', guidance)

    def test_transformers_pin_matches_python_manifest(self):
        manifest = (ROOT / 'requirements-cohere-transcribe.txt').read_text()
        revision = re.search(r'transformers/archive/([a-f0-9]{40})\.zip', manifest)[1]
        recipe = (ROOT / 'nix/cohere-python.nix').read_text()
        self.assertIn(f'revision = "{revision}";', recipe)
        self.assertIn('cudaSupport = false; rocmSupport = false;', recipe)
