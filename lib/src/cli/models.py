"""
Model management commands for hyprwhspr — pywhispercpp (whisper.cpp),
ONNX-ASR, faster-whisper and Cohere transcribe model families
"""

import os
from pathlib import Path

from .onnx import resolve_model, prepare_model, orukeet_needs_onnx

try:
    from ..config_manager import ConfigManager
except ImportError:
    from config_manager import ConfigManager

try:
    from ..paths import RECORDING_CONTROL_FILE, MODEL_UNLOADED_FILE
except ImportError:
    from paths import RECORDING_CONTROL_FILE, MODEL_UNLOADED_FILE

try:
    from ..backend_installer import (VENV_DIR, PYWHISPERCPP_MODELS_DIR, cohere_python as _cohere_python,
                                     download_cohere_transcribe_model as _download_cohere,
                                     download_qwen3_asr_model as _download_qwen,
                                     resolve_cohere_install_model, set_install_state)
except ImportError:
    from backend_installer import (VENV_DIR, PYWHISPERCPP_MODELS_DIR, cohere_python as _cohere_python,
                                   download_cohere_transcribe_model as _download_cohere,
                                   download_qwen3_asr_model as _download_qwen,
                                   resolve_cohere_install_model, set_install_state)

try:
    from ..qwen3_asr_runtime import QWEN3_ASR_MODELS
except ImportError:
    from qwen3_asr_runtime import QWEN3_ASR_MODELS

try:
    from ..backend_utils import normalize_backend, COHERE_LANGUAGES, COHERE_MODELS, cohere_cache_dir, cohere_model_cached
except ImportError:
    from backend_utils import normalize_backend, COHERE_LANGUAGES, COHERE_MODELS, cohere_cache_dir, cohere_model_cached

try:
    from ..output_control import (log_info, log_success, log_warning, log_error,
                                  run_command)
except ImportError:
    from output_control import (log_info, log_success, log_warning, log_error,
                                run_command)


# Selectable Whisper models, shared by the setup prompt and `model list`.
# Single source of truth so the two never drift.
MULTILINGUAL_MODELS = [
    ('tiny', 'Fastest, least accurate'),
    ('base', 'Good balance (recommended)'),
    ('small', 'Better accuracy'),
    ('medium', 'High accuracy'),
    ('large-v3-turbo', 'Fast, near-large-v3 accuracy, requires GPU'),
    ('large', 'Best accuracy, requires GPU'),
    ('large-v3', 'Latest large model, requires GPU'),
]
ENGLISH_ONLY_MODELS = [
    ('tiny.en', 'Fastest, least accurate (English only)'),
    ('base.en', 'Good balance (English only, recommended)'),
    ('small.en', 'Better accuracy (English only)'),
    ('medium.en', 'High accuracy (English only)'),
]


# ==================== Model Commands ====================

def _send_model_control(command: str) -> bool:
    """Send a model_unload or model_reload command to the running service via FIFO."""
    import stat, select
    if not RECORDING_CONTROL_FILE.exists():
        log_error("Recording control file not found — is the hyprwhspr service running?")
        log_info("Start it with: systemctl --user start hyprwhspr")
        return False
    try:
        file_stat = RECORDING_CONTROL_FILE.stat()
        is_fifo = stat.S_ISFIFO(file_stat.st_mode)
    except Exception:
        is_fifo = False
    try:
        if is_fifo:
            fd = os.open(str(RECORDING_CONTROL_FILE), os.O_WRONLY | os.O_NONBLOCK)
            fd_closed = False
            try:
                _, ready, _ = select.select([], [fd], [], 2.0)
                if not ready:
                    os.close(fd)
                    fd_closed = True
                    log_error("Service not responding (timeout)")
                    return False
                os.write(fd, (command + '\n').encode())
            finally:
                if not fd_closed:
                    os.close(fd)
        else:
            RECORDING_CONTROL_FILE.write_text(command + '\n')
        return True
    except OSError as e:
        if e.errno == 6:
            log_error("Service not listening on control FIFO — is hyprwhspr running?")
        else:
            log_error(f"Failed to send command: {e}")
        return False
    except Exception as e:
        log_error(f"Failed to send command: {e}")
        return False


def model_command(action: str, model_name: str = None) -> bool:
    """Handle model subcommands"""
    config = ConfigManager()
    backend = normalize_backend(config.get_setting('transcription_backend', 'pywhispercpp'))

    explicit_model = model_name

    if action == 'download' and orukeet_needs_onnx(explicit_model, backend):
        return False

    # unload / reload are valid for any local-model backend
    if action == 'unload':
        if backend in ('rest-api', 'realtime-ws'):
            log_error(f"Model unload not applicable for backend: {backend}")
            log_info("Only local backends (pywhispercpp, faster-whisper, onnx-asr, cohere-transcribe, qwen3-asr) hold GPU memory.")
            return False
        if MODEL_UNLOADED_FILE.exists():
            log_warning("Model is already unloaded.")
            log_info("Reload it with: hyprwhspr model reload")
            return True
        log_info("Sending model unload request to service...")
        success = _send_model_control('model_unload')
        if success:
            log_success("Model unload requested — GPU resources will be freed.")
        return success

    if action == 'reload':
        if backend in ('rest-api', 'realtime-ws'):
            log_error(f"Model reload not applicable for backend: {backend}")
            return False
        # No marker check: an idle unload leaves none. The service answers
        # "Model already loaded" when there is nothing to do.
        log_info("Sending model reload request to service...")
        success = _send_model_control('model_reload')
        if success:
            log_success("Model reload requested — the service loads it if it is unloaded.")
        return success

    if backend == 'parakeet-cpp':
        try:
            from ..parakeet_cpp_runtime import MODEL_ID
            from ..parakeet_cpp_installer import download_model as download_parakeet_model
        except ImportError:
            from parakeet_cpp_runtime import MODEL_ID
            from parakeet_cpp_installer import download_model as download_parakeet_model
        if explicit_model and explicit_model != MODEL_ID:
            log_error(f'Parakeet.cpp supports only {MODEL_ID}')
            return False
        if action == 'download':
            return download_parakeet_model(explicit_model or MODEL_ID)
        if action == 'list':
            print(f'Parakeet.cpp (experimental): {MODEL_ID}')
            return True
        if action == 'status':
            parakeet_cpp_model_status(config)
            return True
        log_error(f'Unknown model action: {action}')
        return False

    if backend == 'qwen3-asr':
        selected = explicit_model or config.get_setting('qwen3_asr_model', '1.7b-q8_0')
        if action == 'download':
            return _download_qwen(selected)
        if action == 'list':
            notes = {
                '1.7b-q8_0': 'recommended',
                'oruk-fourier-2b': 'English only, non-commercial',
            }
            print("Available Qwen3-ASR models (decoder + projector):")
            for name in QWEN3_ASR_MODELS:
                note = notes.get(name)
                marker = f" ({note})" if note else ""
                print(f"  - {name}{marker}")
            return True
        if action == 'status':
            qwen3_asr_model_status(config)
            return True
        log_error(f"Unknown model action: {action}")
        return False

    if backend == 'faster-whisper':
        if action == 'download':
            return download_faster_whisper_model(
                explicit_model or config.get_setting('faster_whisper_model') or 'base')
        elif action == 'list':
            list_faster_whisper_models()
            return True
        elif action == 'status':
            faster_whisper_model_status()
            return True
        else:
            log_error(f"Unknown model action: {action}")
            return False
    elif backend == 'onnx-asr':
        if action == 'list':
            list_onnx_asr_models()
            return True
        elif action == 'status':
            onnx_asr_model_status(config)
            return True
        elif action == 'download':
            settings = config.get_all_settings()
            selection = resolve_model(settings, explicit_model)
            if not prepare_model(selection):
                return False
            if selection[0] != resolve_model(settings)[0]:
                log_info(f"{selection[0]} is ready but not selected; switch with 'hyprwhspr setup'.")
            return True
        else:
            log_error(f"Unknown model action: {action}")
            return False
    elif backend == 'cohere-transcribe':
        if action == 'list':
            list_cohere_transcribe_models(config)
            return True
        elif action == 'status':
            cohere_transcribe_model_status(config)
            return True
        elif action == 'download':
            return download_cohere_transcribe_model(explicit_model, config)
        else:
            log_error(f"Unknown model action: {action}")
            return False
    elif backend in ('pywhispercpp', 'cpu', 'nvidia', 'amd', 'vulkan'):
        if action == 'download':
            return download_model(explicit_model or config.get_setting('model') or 'base')
        elif action == 'list':
            list_models()
            return True
        elif action == 'status':
            model_status()
            return True
        else:
            log_error(f"Unknown model action: {action}")
            return False
    else:
        log_error(f"Model {action} not applicable for backend: {backend}")
        return False


def download_model(model_name: str = 'base'):
    """Download pywhispercpp model with progress feedback"""
    from backend_installer import download_pywhispercpp_model

    return download_pywhispercpp_model(model_name)


def list_models():
    """List available models"""
    print("Available models:\n")

    print("Multilingual models (support all languages, auto-detect):")
    for name, desc in MULTILINGUAL_MODELS:
        print(f"  - {name} - {desc}")

    print("\nEnglish-only models (smaller, faster, English only):")
    for name, desc in ENGLISH_ONLY_MODELS:
        print(f"  - {name} - {desc}")

    print("\nNote: Use multilingual models for non-English languages or mixed-language content.")
    print("      Use English-only (.en) models for English-only content (smaller file size).")


def model_status():
    """Check installed pywhispercpp (Whisper.cpp) models in ~/.local/share/pywhispercpp/models"""
    if not PYWHISPERCPP_MODELS_DIR.exists():
        log_warning("Models directory does not exist")
        return

    models = list(PYWHISPERCPP_MODELS_DIR.glob('ggml-*.bin'))

    if not models:
        log_warning("No models installed")
        return

    print("Installed models:")
    for model in sorted(models):
        size = model.stat().st_size / (1024 * 1024)  # MB
        print(f"  - {model.name} ({size:.1f} MB)")


def qwen3_asr_model_status(config=None):
    """Report the Qwen3-ASR sidecar runtime and the configured model pair.

    Takes an existing ConfigManager like cohere_transcribe_model_status does;
    constructing its own printed a second "Configuration loaded" banner into
    `hyprwhspr status`.
    """
    try:
        from ..installation import NIX_REPAIR_HINT, is_nix_install
        from ..qwen3_asr_runtime import (DEFAULT_MODEL, QWEN3_ASR_DEVICES,
                                         model_installed, nix_runtime_root,
                                         runtime_installed, runtime_release)
    except ImportError:
        from installation import NIX_REPAIR_HINT, is_nix_install
        from qwen3_asr_runtime import (DEFAULT_MODEL, QWEN3_ASR_DEVICES,
                                       model_installed, nix_runtime_root,
                                       runtime_installed, runtime_release)
    devices = [d for d in QWEN3_ASR_DEVICES if runtime_installed(d)]
    if devices:
        log_success(f"llama.cpp runtime {runtime_release()}: {', '.join(devices)}")
    else:
        log_warning(f"llama.cpp runtime {runtime_release()} is not installed")
        if nix_runtime_root() is not None:
            # The package ships the runtime; its store path is broken or gone.
            log_info(NIX_REPAIR_HINT)
        elif is_nix_install():
            log_info('Add "qwen3-asr" to services.hyprwhspr.extraBackends, or install .#hyprwhspr-qwen.')
        else:
            log_info("Run 'hyprwhspr setup' to install the Qwen3-ASR sidecar.")

    # Only the configured pair is a health signal; the others are alternatives,
    # so warning about them made every healthy install look broken.
    config = config or ConfigManager()
    configured = config.get_setting('qwen3_asr_model', DEFAULT_MODEL)
    if model_installed(configured):
        log_success(f"Model installed: {configured}")
    else:
        log_warning(f"Configured model not installed: {configured}")
        log_info("Run 'hyprwhspr model download' to fetch the decoder/projector pair.")
    others = [n for n in QWEN3_ASR_MODELS if n != configured and model_installed(n)]
    if others:
        log_info(f"Also present: {', '.join(others)}")


def onnx_asr_model_status(config=None):
    """Check the configured ONNX model's local cache without downloading."""
    config = config or ConfigManager()
    selected = config.get_setting('onnx_asr_model', 'nemo-parakeet-tdt-0.6b-v3')
    log_info(f'Configured ONNX model: {selected}')
    try:
        from ..orukeet import hub_cache_dir, cache_state
    except ImportError:
        from orukeet import hub_cache_dir, cache_state
    # Status only reads the cache; hashing and repair belong to model download.
    if selected == 'orukeet':
        state = cache_state()
        if state == 'verified':
            log_success("Orukeet model present and verified")
        elif state == 'unverified':
            log_info("Orukeet present, not yet verified: hyprwhspr model download")
        else:
            log_warning("Orukeet not downloaded: hyprwhspr model download")
        return
    root = hub_cache_dir()
    # onnx-asr aliases mostly resolve to istupakov/<name without nemo->-onnx.
    repo = selected if '/' in selected else f"istupakov/{selected.removeprefix('nemo-')}-onnx"
    cache = root / ('models--' + repo.replace('/', '--'))
    if (cache / 'snapshots').is_dir():
        log_info(f'Cache files present (initialization not checked): {cache}')
    elif '/' in selected or selected == 'nemo-parakeet-tdt-0.6b-v3':
        log_warning(f'No matching cache found for {selected} in {root}')
    else:
        # A few aliases share or rename their repo, so a miss is not proof of absence.
        log_info(f'No cache folder found for {selected} (looked for {cache.name})')
    log_info("Verify readiness with: hyprwhspr model download")


def list_onnx_asr_models():
    """List supported onnx-asr model choices."""
    print("Parakeet (onnx-asr) model:\n")
    print("  - nemo-parakeet-tdt-0.6b-v3  (~1 GB, downloaded during setup)")
    print("  - orukeet  (~672 MB INT8, optional; select under Parakeet in setup)")
    print()
    print("Storage: ~/.cache/huggingface/hub/")
    print("To check if the model is cached: hyprwhspr model status")
    print("The model downloads automatically when the onnx-asr backend starts.")


def _cache_bytes(folder):
    """Size of a Hugging Face cache, following its links but counting each file once."""
    files = (f.stat() for f in folder.rglob('*') if f.is_file())
    return sum({(s.st_dev, s.st_ino): s.st_size for s in files}.values())


# ==================== Cohere Transcribe Model Commands ====================

def cohere_transcribe_model_status(config=None):
    """Report cached Cohere Transcribe models and the effective language."""
    config = config or ConfigManager(verbose=False)
    setting = config.get_setting('cohere_transcribe_model', 'auto')
    found = False
    for model, (_, _, label, _) in COHERE_MODELS.items():
        cache = cohere_cache_dir(model)
        if cohere_model_cached(model):
            found = True
            total = _cache_bytes(cache)
            log_success(f"  {label} ({total / 1024 ** 3:.1f} GB)")
        elif cache.exists():
            log_warning(f"  {label} is incomplete. Run: hyprwhspr model download {model}")
    if not found:
        log_warning("No Cohere Transcribe model downloaded.")
        log_info("Run: hyprwhspr model download")
    log_info(f"  Model setting: {setting}")

    legacy = cohere_cache_dir('2.0').with_name('models--CohereLabs--cohere-transcribe-03-2026')
    if legacy.exists():
        log_info(f"  Unused: {legacy.name}. Delete it to free space.")

    language = (config.get_setting('language', None) or '').lower()
    if not language:
        log_info("  Language: auto-detect")
    elif language in COHERE_LANGUAGES:
        log_info(f"  Language: {language}")
    else:
        log_warning(f"  Language: {language} - unsupported, transcription will fail")
        log_info(f"  Supported: {' '.join(COHERE_LANGUAGES)}")


def list_cohere_transcribe_models(config=None):
    """List Cohere Transcribe models."""
    config = config or ConfigManager(verbose=False)
    setting = config.get_setting('cohere_transcribe_model', 'auto')
    print("Cohere Transcribe models:\n")
    for model, (repo, _, label, size) in COHERE_MODELS.items():
        marker = "  (selected)" if model == setting else ""
        print(f"  - {model:<9} {label}  {size}{marker}")
    marker = "  (selected)" if setting not in COHERE_MODELS else ""
    auto = resolve_cohere_install_model(config, 'auto')
    print(f"  - {'auto':<9} 2.0 on NVIDIA with 6 GB or more, else Nano · here: {COHERE_MODELS[auto][2]}{marker}")
    print()
    print("Storage: ~/.cache/huggingface/hub/")
    print("Precision: bfloat16 on GPU and on CPUs with native support, else float32")


def ensure_cohere_model(setting=None, config=None):
    """Download the Cohere model the service will load unless it is already cached."""
    model = resolve_cohere_install_model(config, setting)
    if cohere_model_cached(model):
        log_success(f"Cohere {COHERE_MODELS[model][2]} ready")
        return True
    return download_cohere_transcribe_model(model, config)


def download_cohere_transcribe_model(explicit_model=None, config=None):
    """Download (or resume) the selected Cohere Transcribe model."""
    if explicit_model and explicit_model != 'auto' and explicit_model not in COHERE_MODELS:
        log_error(f"Unknown Cohere model: {explicit_model}. Choose: auto, {', '.join(COHERE_MODELS)}")
        return False
    python, hint = _cohere_python()
    if python is None:
        log_error(hint)  # nothing to resume: the environment itself is missing
        return False
    model = explicit_model if explicit_model in COHERE_MODELS else resolve_cohere_install_model(config, explicit_model)
    _, _, label, size = COHERE_MODELS[model]
    log_info(f"Downloading Cohere {label} ({size})...")
    success, diagnostic = _download_cohere(model)
    if success:
        log_success("Model downloaded and cached successfully")
        set_install_state('completed')
        return True
    error = diagnostic or "Download failed"
    log_error(error)
    set_install_state('failed', error)
    log_info("Run this command again to resume the cached download.")
    return False


# ==================== faster-whisper Model Commands ====================

FASTER_WHISPER_MODELS = [
    ('tiny',            '~75 MB',   'Fastest, lowest accuracy'),
    ('base',            '~145 MB',  'Good balance (recommended for CPU)'),
    ('small',           '~484 MB',  'Better accuracy, still fast'),
    ('medium',          '~1.5 GB',  'High accuracy'),
    ('large-v3',        '~3.1 GB',  'Best accuracy (INT8 on GPU ~3.1 GB VRAM)'),
    ('large-v3-turbo',  '~1.6 GB',  'Fast + accurate, recommended for NVIDIA GPUs'),
    ('distil-large-v3', '~1.5 GB',  'Distilled large-v3, great CPU/GPU balance'),
]


def list_faster_whisper_models():
    """List available faster-whisper models"""
    print("Available faster-whisper models:\n")
    print(f"  {'Model':<22} {'Size (INT8)':<12} Notes")
    print(f"  {'-'*22} {'-'*12} {'-'*35}")
    for model_name, size, notes in FASTER_WHISPER_MODELS:
        print(f"  {model_name:<22} {size:<12} {notes}")
    print()
    print("Models are downloaded automatically from HuggingFace on first load.")
    print("Storage: ~/.cache/huggingface/hub/")
    print()
    print("To download a model manually:")
    print("  hyprwhspr model download large-v3-turbo")


def download_faster_whisper_model(model_name: str = 'base'):
    """Download a faster-whisper model via the venv Python (triggers HuggingFace download)"""
    log_info(f"Downloading faster-whisper model: {model_name}")
    print("Models are fetched from HuggingFace. This may take a while for large models.")

    venv_python = VENV_DIR / 'bin' / 'python'
    if not venv_python.exists():
        log_error("faster-whisper venv not found. Run: hyprwhspr setup and select faster-whisper")
        return False

    download_script = (
        'from faster_whisper import WhisperModel; '
        f'print("Downloading {model_name}...", flush=True); '
        f'WhisperModel("{model_name}", device="cpu", compute_type="float32"); '
        'print("Download complete", flush=True)'
    )
    try:
        run_command([str(venv_python), '-c', download_script], check=True)
        log_success(f"Model '{model_name}' downloaded successfully.")
        print("Storage: ~/.cache/huggingface/hub/")
        return True
    except Exception as e:
        log_error(f"Failed to download model '{model_name}': {e}")
        return False


def faster_whisper_model_status():
    """Report which faster-whisper models are installed"""
    hf_hub_dir = Path.home() / '.cache' / 'huggingface' / 'hub'
    if not hf_hub_dir.exists():
        log_warning("HuggingFace cache directory does not exist (~/.cache/huggingface/hub/)")
        log_warning("No faster-whisper models downloaded yet.")
        return

    # faster-whisper resolves model names across HF namespaces: the classic
    # Systran/faster-whisper-* family and the newer mobiuslabsgmbh/
    # faster-whisper-* family (large-v3-turbo, turbo). Scan the whole
    # 'models--*--faster-whisper-*' pattern instead of hardcoding Systran.
    model_dirs = sorted(
        hf_hub_dir.glob('models--*--faster-whisper-*'),
        key=lambda d: d.name)
    if not model_dirs:
        log_warning("No faster-whisper models found in ~/.cache/huggingface/hub/")
        return

    print("Installed faster-whisper models:")
    for model_dir in model_dirs:
        model_name = model_dir.name.split('--', 2)[-1]
        model_name = model_name.replace('faster-whisper-', '', 1)
        # Calculate total size
        total_bytes = _cache_bytes(model_dir)
        size_mb = total_bytes / (1024 * 1024)
        if size_mb >= 1024:
            size_str = f"{size_mb / 1024:.1f} GB"
        else:
            size_str = f"{size_mb:.0f} MB"
        print(f"  - {model_name} ({size_str})")


def parakeet_cpp_model_status(config=None):
    try:
        from .. import parakeet_cpp_runtime as runtime
    except ImportError:
        import parakeet_cpp_runtime as runtime
    config = config or ConfigManager()
    print(f'Parakeet.cpp {runtime.RELEASE} (experimental), ABI {runtime.ABI_VERSION}')
    print(f'Model: {runtime.MODEL_ID} — {"present" if runtime.model_installed() else "missing"}')
    try:
        device = runtime.resolve_device(config, probe=False)
        path = runtime.library_path(device)
        ok, detail = runtime.probe_library(path) if path.is_file() else (False, 'missing')
        print(f'Runtime: {device} — {"ready" if ok else detail}')
    except (RuntimeError, ValueError, OSError) as exc:
        print(f'Runtime unavailable: {exc}')
    print('Repair with hyprwhspr setup → Parakeet → Parakeet.cpp → reinstall.')
