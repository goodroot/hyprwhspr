"""
Cohere Transcribe 2.0 transcription backend (transformers).

Runs CohereLabs/cohere-transcribe-2.0 or its Nano sibling on CUDA (bfloat16)
or CPU (bfloat16 where it is native, else float32).
"""

import contextlib
import os
import sys
import threading
import time
from pathlib import Path
from typing import Optional

try:
    from ..service_log import log
except ImportError:
    from service_log import log

try:
    from ..dependencies import require_package
except ImportError:
    from dependencies import require_package

try:
    from ..installation import repair_hint
except ImportError:
    from installation import repair_hint

np = require_package('numpy')

try:
    from ..backend_utils import (COHERE_LANGUAGES, COHERE_MODELS, COHERE_DEFAULT_MODEL, cohere_cache_dir, cohere_model_cached,
                                 release_memory, resolve_cohere_model)
except ImportError:
    from backend_utils import (COHERE_LANGUAGES, COHERE_MODELS, COHERE_DEFAULT_MODEL, cohere_cache_dir, cohere_model_cached,
                               release_memory, resolve_cohere_model)

from .base import TranscriptionBackend


SAMPLE_RATE = 16000
NEEDS_SETUP = 'Cohere Transcribe 2 is here.\nRun: hyprwhspr setup to update.'


def _cached_model_path(model):
    # The Hub's own lookup rejects snapshots downloaded without the repo's extras.
    if not cohere_model_cached(model):
        raise FileNotFoundError(f'Cohere {COHERE_MODELS[model][2]} is not downloaded')
    return str(cohere_cache_dir(model) / 'snapshots' / COHERE_MODELS[model][1])


def _cpu_runs_bfloat16(torch):
    """Whether this CPU has native bfloat16. Emulated, it is several times slower than float32."""
    try:
        return torch.cpu._is_avx512_bf16_supported() is True
    except Exception:
        return False  # private API: gone or changed means float32


def _cpu_threads(wanted):
    """`wanted`, but no more than one per real core: a second slows Cohere down."""
    try:
        cores = {
            Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text()
            for cpu in os.sched_getaffinity(0)
        }
    except OSError:
        return wanted
    return max(1, min(wanted, len(cores)))


@contextlib.contextmanager
def _quiet_loader_output():
    """Suppress loader noise while preserving output from service threads.

    redirect_stdout/stderr alone affect the entire process, including shortcut
    messages explaining that recording is waiting for background model loading.
    Model initialization and reinitialization are serialized by WhisperManager.
    """
    owner = threading.get_ident()

    class LoaderOutput:
        def __init__(self, stream):
            self.stream = stream

        def write(self, text):
            if threading.get_ident() == owner:
                return len(text)
            return self.stream.write(text)

        def flush(self):
            if threading.get_ident() != owner:
                self.stream.flush()

        def __getattr__(self, name):
            return getattr(self.stream, name)

    with contextlib.redirect_stdout(LoaderOutput(sys.stdout)), \
            contextlib.redirect_stderr(LoaderOutput(sys.stderr)):
        yield


class CohereBackend(TranscriptionBackend):
    """Transformers backend; a CUDA context needs a refresh after long idle."""

    name = 'cohere-transcribe'
    loads_in_background = True

    def __init__(self, manager):
        super().__init__(manager)
        self._cohere_model = None
        self._cohere_processor = None
        self._rejected_languages = set()        # unsupported codes already reported
        self.model_load_error = None            # the fix, shown in the alert and the bar

    @property
    def reinit_on_idle(self):
        # Nothing goes stale on CPU. With no model, a reload is the way back.
        return self._cohere_model is None or self._cohere_model.device.type != 'cpu'

    def _device(self, torch):
        setting = self.config.get_setting('cohere_transcribe_device', 'auto')
        if setting == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            device = setting
        if device == 'cuda' and not torch.cuda.is_available():
            self.model_load_error = 'No CUDA GPU is available.\nSet cohere_transcribe_device to auto or cpu.'
            raise RuntimeError(self.model_load_error)
        # float16 overflows at the -1e9 attention mask fill; bfloat16 shares float32's range.
        dtype_setting = self.config.get_setting('cohere_transcribe_dtype', 'bfloat16')
        if dtype_setting in ('float16', 'bfloat16') and (device == 'cuda' or _cpu_runs_bfloat16(torch)):
            return device, torch.bfloat16
        return device, torch.float32

    def _pick_model(self, torch, device):
        """Resolve the configured model; auto may settle for the other cached one."""
        setting = self.config.get_setting('cohere_transcribe_model', 'auto')
        vram = 0
        if device == 'cuda':
            try:
                vram = int(torch.cuda.get_device_properties(0).total_memory)
            except Exception:
                pass
        wanted = resolve_cohere_model(setting, device, device == 'cuda', vram)
        # Auto may step down to Nano, never up past what the hardware fits.
        others = (COHERE_DEFAULT_MODEL,) if setting not in COHERE_MODELS and wanted != COHERE_DEFAULT_MODEL else ()
        for model in (wanted,) + others:
            try:
                path = _cached_model_path(model)
            except Exception:
                continue
            if model != wanted:
                log(f'[BACKEND] Cohere {wanted} is not downloaded; using cached {model}')
            return model, path
        self.model_load_error = (f'Cohere {COHERE_MODELS[wanted][2]} is not downloaded.\n'
                                 'Run: hyprwhspr model download')
        raise FileNotFoundError(self.model_load_error)

    def _load(self) -> str:
        import torch
        import transformers
        from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

        self.model_load_error = None
        if not hasattr(transformers, 'CohereAsrV2ForConditionalGeneration'):
            self.model_load_error = repair_hint(NEEDS_SETUP)
            raise RuntimeError(f'transformers {transformers.__version__} predates Transcribe 2. {self.model_load_error}')

        device, dtype = self._device(torch)
        if device == 'cpu':
            # PyTorch may otherwise use every logical CPU, which is slower.
            torch.set_num_threads(_cpu_threads(int(self.config.get_setting('threads', 4))))
        model, path = self._pick_model(torch, device)
        log(f'[BACKEND] Loading Cohere {COHERE_MODELS[model][2]} (device={device}, dtype={dtype})')
        with _quiet_loader_output():
            self._cohere_processor = AutoProcessor.from_pretrained(path, local_files_only=True)
            self._cohere_model = AutoModelForSpeechSeq2Seq.from_pretrained(
                path, dtype=dtype, local_files_only=True,
            ).to(device)
        self._cohere_model.eval()
        self.current_model = COHERE_MODELS[model][0]
        return self.current_model

    def initialize(self) -> bool:
        """Load the configured Cohere Transcribe model."""
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            self.model_load_error = repair_hint('Run: hyprwhspr setup and select cohere-transcribe')
            log(f'ERROR: cohere-transcribe dependencies not installed. {self.model_load_error}')
            return False

        try:
            model_id = self._load()
            log('[BACKEND] Cohere Transcribe ready')
        except Exception as e:
            self.unload()
            log(f'ERROR: Failed to load Cohere Transcribe model: {e}')
            if not self.model_load_error:
                import traceback
                traceback.print_exc()
            return False

        # Surface a broken language at startup rather than on first recording.
        # Never fail init over it: an unusable secondary shortcut must not take
        # the whole service down.
        checked = ['language']
        if self.config.get_setting('secondary_shortcut', None):
            checked.append('secondary_language')  # dead config otherwise
        for setting in checked:
            value = (self.config.get_setting(setting, None) or '').lower()
            if value and value not in self._supported_languages():
                self._reject_language(value, setting)

        self.current_model = model_id
        self.ready = True
        self._last_use_time = time.monotonic()
        return True

    def _supported_languages(self) -> tuple:
        return COHERE_LANGUAGES

    def _reject_language(self, language: str, setting: str) -> None:
        """Report an unsupported language; the model would only raise on it."""
        supported = ' '.join(sorted(self._supported_languages()))
        log(f"[ERROR] cohere-transcribe does not support {setting} '{language}'")
        log(f"        supported: {supported}")

        if language in self._rejected_languages:
            return
        self._rejected_languages.add(language)
        try:
            from desktop_notify import notify
            notify("hyprwhspr",
                   f"Unsupported language '{language}' for cohere-transcribe.\nSupported: {supported}",
                   urgency="critical")
        except Exception:
            pass  # Best effort notification

    def transcribe(self, audio_data: np.ndarray, sample_rate: int = 16000,
                   language_override: Optional[str] = None) -> str:
        """Transcribe using Cohere Transcribe (transformers)."""
        model, processor = self._cohere_model, self._cohere_processor
        if model is None or processor is None:
            log('[ERROR] Cohere Transcribe model not initialized')
            return ''

        language = language_override if language_override is not None else self.config.get_setting('language', None)
        language = (language or '').lower() or None  # None: the model detects it
        if language and language not in self._supported_languages():
            self._reject_language(language, 'language')
            return ''

        mode = self.config.get_setting('cohere_transcribe_mode', 'clean')
        if mode not in ('clean', 'verbatim'):
            mode = 'clean'

        try:
            import torch

            if sample_rate != SAMPLE_RATE:
                audio_data = self._resample_audio(audio_data, sample_rate, SAMPLE_RATE)
            inputs = processor.apply_transcription_request(
                np.asarray(audio_data, dtype=np.float32), language=language, transcript_mode=mode,
            ).to(model.device, dtype=model.dtype)
            with torch.inference_mode():
                outputs = model.generate(**inputs)
            texts = processor.decode(outputs, skip_special_tokens=True,
                                     audio_chunk_index=inputs['audio_chunk_index'])
            self._last_use_time = time.monotonic()
            return texts[0].strip() if texts else ''
        except Exception as e:
            log(f'[ERROR] Cohere Transcribe transcription failed: {e}')
            import traceback
            traceback.print_exc()
            return ''

    def reinitialize(self) -> bool:
        """Reload the model after suspend/resume or long idle."""
        try:
            # Drop the old copy first: holding both briefly doubles VRAM (OOM on 8 GB).
            self.unload()
            release_memory()
            log('[MODEL] Reinitializing Cohere Transcribe')
            self._load()
            self._last_use_time = time.monotonic()
            return True
        except Exception as e:
            self.unload()
            log(f'[ERROR] Cohere Transcribe reinitialization failed: {e}')
            return False

    def unload(self) -> None:
        self._cohere_model = None
        self._cohere_processor = None

    @property
    def is_loaded(self) -> bool:
        return self._cohere_model is not None
