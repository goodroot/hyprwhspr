"""
faster-whisper transcription backend (CTranslate2).

Loads a CTranslate2 Whisper model with CUDA INT8 when available, falling
back to CPU when CUDA libraries are missing or fail at inference time.
"""

import os
import time
from typing import Optional

try:
    from ..service_log import log
except ImportError:
    from service_log import log

try:
    from ..dependencies import require_package
    from ..text_script import join_segments
    from ..backend_utils import release_memory
except ImportError:
    from dependencies import require_package
    from text_script import join_segments
    from backend_utils import release_memory

np = require_package('numpy')

from .base import TranscriptionBackend


class FasterWhisperBackend(TranscriptionBackend):
    """CTranslate2 backend; GPU context needs a refresh after suspend/resume."""

    name = 'faster-whisper'
    # Not loaded in the background: initialize() edits LD_LIBRARY_PATH and dlopens
    # CUDA libs globally, which is only safe before other threads start.
    reinit_on_resume = True

    def __init__(self, manager):
        super().__init__(manager)
        # faster-whisper model (CTranslate2)
        self._faster_whisper_model = None

    @property
    def reinit_after_sleep(self):
        # Nothing goes stale on CPU. With no model, a reload is the way back.
        # The loaded model knows where it landed; the config may only say 'auto'.
        model = getattr(self._faster_whisper_model, 'model', None)
        return getattr(model, 'device', None) != 'cpu'

    @staticmethod
    def _resolve_compute_type(compute_type, device):
        # int8 on CPU too: float32 holds ~3-4x the weights in RAM and runs slower.
        # A device without int8 kernels would refuse the load, so ask first.
        if compute_type != 'auto':
            return compute_type
        try:
            import ctranslate2
            if 'int8' not in ctranslate2.get_supported_compute_types(device):
                return 'default'
        except Exception:
            pass
        return 'int8'

    def _load_model(self, WhisperModel, model_name, device, compute_type):
        # CTranslate2 otherwise picks its own thread count and ignores `threads`.
        return WhisperModel(model_name, device=device, compute_type=compute_type,
                            cpu_threads=int(self.config.get_setting('threads', 4)))

    def initialize(self) -> bool:
        """Configure faster-whisper backend (CTranslate2, CUDA INT8)"""
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            log('ERROR: faster-whisper not installed. Run: hyprwhspr setup and select faster-whisper')
            return False

        model_name = self.config.get_setting('faster_whisper_model', 'base')
        device = self.config.get_setting('faster_whisper_device', 'auto')
        compute_type = self.config.get_setting('faster_whisper_compute_type', 'auto')

        # Resolve 'auto' device
        if device == 'auto':
            device = 'cpu'  # default
            try:
                import ctranslate2
                if ctranslate2.get_cuda_device_count() > 0:
                    # GPU visible — verify compute libraries are actually loadable.
                    # CTranslate2 loads libcublas lazily; a missing library won't
                    # surface until the first encode(), so we probe upfront.
                    # Check both: system libcublas.so.12 AND pip-installed nvidia-cublas-cu12
                    # (CTranslate2 ≥ 4.0 searches Python package dirs for nvidia libs).
                    cuda_libs_ok = False
                    try:
                        import ctypes
                        ctypes.CDLL('libcublas.so.12')
                        cuda_libs_ok = True
                    except OSError:
                        pass
                    if not cuda_libs_ok:
                        try:
                            import importlib.util
                            if importlib.util.find_spec('nvidia.cublas') is not None:
                                cuda_libs_ok = True
                        except Exception:
                            pass
                    if cuda_libs_ok:
                        device = 'cuda'
                        # Preload pip-installed nvidia CUDA libs with RTLD_GLOBAL so
                        # CTranslate2 can find them at inference time.
                        # LD_LIBRARY_PATH alone is unreliable because the dynamic linker
                        # may cache search paths at process startup. Preloading by full
                        # path registers the library under its SONAME in the linker table,
                        # so any subsequent dlopen("libcublas.so.12") finds it already loaded.
                        try:
                            import ctypes as _ctypes
                            import glob as _glob
                            import site as _site
                            _site_dirs = []
                            try:
                                _site_dirs.extend(_site.getsitepackages())
                            except Exception:
                                pass
                            try:
                                _site_dirs.append(_site.getusersitepackages())
                            except Exception:
                                pass
                            _preloaded = []
                            for _sd in _site_dirs:
                                for _pkg, _soname in [('cublas', 'libcublas.so.12'), ('cudnn', 'libcudnn.so.9')]:
                                    _lib_dir = os.path.join(_sd, 'nvidia', _pkg, 'lib')
                                    if not os.path.isdir(_lib_dir):
                                        continue
                                    # Also add to LD_LIBRARY_PATH as belt-and-suspenders
                                    _ld = os.environ.get('LD_LIBRARY_PATH', '')
                                    if _lib_dir not in _ld:
                                        os.environ['LD_LIBRARY_PATH'] = f"{_lib_dir}:{_ld}" if _ld else _lib_dir
                                    # Preload: try exact soname, then versioned variants
                                    _candidates = (
                                        [os.path.join(_lib_dir, _soname)]
                                        + sorted(_glob.glob(os.path.join(_lib_dir, _soname + '.*')))
                                    )
                                    for _lib_path in _candidates:
                                        if os.path.exists(_lib_path):
                                            try:
                                                _ctypes.CDLL(_lib_path, _ctypes.RTLD_GLOBAL)
                                                _preloaded.append(os.path.basename(_lib_path))
                                                break
                                            except OSError:
                                                continue
                            if _preloaded:
                                log(f'[BACKEND] Preloaded CUDA libs: {", ".join(_preloaded)}')
                        except Exception as _e:
                            log(f'[WARN] Could not preload CUDA libs: {_e}')
                    else:
                        log('[WARN] NVIDIA GPU detected but CUDA libraries not found.')
                        log('[WARN] Re-run: hyprwhspr setup (select faster-whisper) to install CUDA libs.')
                        log('[WARN] Falling back to CPU.')
            except Exception:
                pass

        compute_type = self._resolve_compute_type(compute_type, device)

        try:
            log(f'[BACKEND] Loading faster-whisper model: {model_name} (device={device}, compute_type={compute_type})')
            self._faster_whisper_model = self._load_model(WhisperModel, model_name, device, compute_type)
            log(f'[BACKEND] faster-whisper ready (model={model_name}, device={device}, compute_type={compute_type})')
        except Exception as e:
            log(f'ERROR: Failed to load faster-whisper model: {e}')
            import traceback
            traceback.print_exc()
            return False

        self.current_model = model_name
        self.ready = True
        self._last_use_time = time.monotonic()
        return True

    def transcribe(self, audio_data: np.ndarray, sample_rate: int = 16000,
                   language_override: Optional[str] = None) -> str:
        """Transcribe using faster-whisper (CTranslate2)."""
        if self._faster_whisper_model is None:
            log('[ERROR] faster-whisper model not initialized')
            return ''
        audio_data = self._resample_audio(audio_data, sample_rate, 16000)

        language = language_override if language_override is not None else self.config.get_setting('language', None)

        # Detect before transcribing so the prompt matches the spoken language.
        # faster-whisper otherwise detects internally, too late to choose one;
        # passing the result back as `language` skips that pass, not adds one.
        detected_prob = None
        if not language:
            multilingual = getattr(
                getattr(self._faster_whisper_model, 'model', None), 'is_multilingual',
                not str(self.current_model or '').endswith('.en'),
            )
            if not multilingual:
                language = 'en'
        if not language:
            try:
                language, detected_prob = self._faster_whisper_model.detect_language(audio_data)[:2]
            except Exception as e:
                log(f'[WARN] language auto-detect failed: {e}; letting faster-whisper detect')
                language = None

        whisper_prompt, prompt_source = self.resolve_whisper_prompt(language)
        if detected_prob is not None:
            log(f'[LANG] auto-detected: {language} (p={detected_prob:.2f}), prompt={prompt_source}')

        vad_filter = self.config.get_setting('faster_whisper_vad_filter', True)
        task = self.config.get_setting('task', 'transcribe')

        try:
            transcribe_kwargs = {
                'vad_filter': vad_filter,
                'beam_size': self.config.get_setting('beam_size', 5),
                'task': task,
            }
            if language:
                transcribe_kwargs['language'] = language
            if whisper_prompt:
                transcribe_kwargs['initial_prompt'] = whisper_prompt

            segments, _ = self._faster_whisper_model.transcribe(audio_data, **transcribe_kwargs)
            result = join_segments(seg.text for seg in segments)
            self._last_use_time = time.monotonic()
            return result
        except RuntimeError as e:
            if 'cannot be loaded' in str(e) or 'not found' in str(e):
                log(f'[WARN] CUDA library unavailable ({e}), falling back to CPU')
                if self.reinitialize(force_cpu=True):
                    try:
                        segments, _ = self._faster_whisper_model.transcribe(audio_data, **transcribe_kwargs)
                        result = join_segments(seg.text for seg in segments)
                        self._last_use_time = time.monotonic()
                        return result
                    except Exception as retry_e:
                        log(f'[ERROR] faster-whisper CPU fallback failed: {retry_e}')
                return ''
            log(f'[ERROR] faster-whisper transcription failed: {e}')
            import traceback
            traceback.print_exc()
            return ''
        except Exception as e:
            log(f'[ERROR] faster-whisper transcription failed: {e}')
            import traceback
            traceback.print_exc()
            return ''

    def reinitialize(self, force_cpu: bool = False) -> bool:
        """Reinitialize faster-whisper model after suspend/resume or CUDA library failure."""
        try:
            from faster_whisper import WhisperModel
            model_name = self.config.get_setting('faster_whisper_model', 'base')
            if force_cpu:
                device = 'cpu'
                compute_type = self._resolve_compute_type('auto', 'cpu')
                log('[MODEL] Reinitializing faster-whisper on CPU (CUDA libraries unavailable)')
            else:
                device = self.config.get_setting('faster_whisper_device', 'auto')
                compute_type = self.config.get_setting('faster_whisper_compute_type', 'auto')
                if device == 'auto':
                    device = 'cpu'
                    try:
                        import ctranslate2
                        if ctranslate2.get_cuda_device_count() > 0:
                            cuda_libs_ok = False
                            try:
                                import ctypes
                                ctypes.CDLL('libcublas.so.12')
                                cuda_libs_ok = True
                            except OSError:
                                pass
                            if not cuda_libs_ok:
                                try:
                                    import importlib.util
                                    if importlib.util.find_spec('nvidia.cublas') is not None:
                                        cuda_libs_ok = True
                                except Exception:
                                    pass
                            if cuda_libs_ok:
                                device = 'cuda'
                                try:
                                    import ctypes as _ctypes
                                    import glob as _glob
                                    import site as _site
                                    _site_dirs = []
                                    try:
                                        _site_dirs.extend(_site.getsitepackages())
                                    except Exception:
                                        pass
                                    try:
                                        _site_dirs.append(_site.getusersitepackages())
                                    except Exception:
                                        pass
                                    for _sd in _site_dirs:
                                        for _pkg, _soname in [('cublas', 'libcublas.so.12'), ('cudnn', 'libcudnn.so.9')]:
                                            _lib_dir = os.path.join(_sd, 'nvidia', _pkg, 'lib')
                                            if not os.path.isdir(_lib_dir):
                                                continue
                                            _ld = os.environ.get('LD_LIBRARY_PATH', '')
                                            if _lib_dir not in _ld:
                                                os.environ['LD_LIBRARY_PATH'] = f"{_lib_dir}:{_ld}" if _ld else _lib_dir
                                            _candidates = (
                                                [os.path.join(_lib_dir, _soname)]
                                                + sorted(_glob.glob(os.path.join(_lib_dir, _soname + '.*')))
                                            )
                                            for _lib_path in _candidates:
                                                if os.path.exists(_lib_path):
                                                    try:
                                                        _ctypes.CDLL(_lib_path, _ctypes.RTLD_GLOBAL)
                                                        break
                                                    except OSError:
                                                        continue
                                except Exception:
                                    pass
                    except Exception:
                        pass
                compute_type = self._resolve_compute_type(compute_type, device)
            # Drop the old copy first: holding both briefly doubles VRAM.
            self.unload()
            release_memory()
            self._faster_whisper_model = self._load_model(WhisperModel, model_name, device, compute_type)
            self._last_use_time = time.monotonic()
            return True
        except Exception as e:
            self.unload()
            log(f'[ERROR] faster-whisper reinitialization failed: {e}')
            return False

    def unload(self) -> None:
        self._faster_whisper_model = None

    @property
    def is_loaded(self) -> bool:
        return self._faster_whisper_model is not None
