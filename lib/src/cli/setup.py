"""
Interactive setup command and permissions setup for hyprwhspr
"""

import getpass
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Optional

from rich.prompt import Prompt, Confirm

from .onnx import resolve_model, prepare_selection, save_selection

try:
    from ..onnx_model import DEFAULT_MODEL as DEFAULT_ONNX_MODEL
except ImportError:
    from onnx_model import DEFAULT_MODEL as DEFAULT_ONNX_MODEL

try:
    from ..config_manager import ConfigManager
except ImportError:
    from config_manager import ConfigManager

try:
    from ..paths import CONFIG_FILE
except ImportError:
    from paths import CONFIG_FILE

try:
    from ..backend_utils import (BACKEND_DISPLAY_NAMES, BACKEND_SUMMARIES, COHERE_MODELS,
                                 LOCAL_INSTALL_BACKENDS, normalize_backend)
except ImportError:
    from backend_utils import (BACKEND_DISPLAY_NAMES, BACKEND_SUMMARIES, COHERE_MODELS,
                               LOCAL_INSTALL_BACKENDS, normalize_backend)

try:
    from ..backend_installer import (install_backend, VENV_DIR, choose_cohere_model,
                                     dependencies_changed_since_setup)
except ImportError:
    from backend_installer import (install_backend, VENV_DIR, choose_cohere_model,
                                   dependencies_changed_since_setup)

try:
    from ..qwen3_asr_runtime import DEFAULT_MODEL as DEFAULT_QWEN_MODEL
except ImportError:
    from qwen3_asr_runtime import DEFAULT_MODEL as DEFAULT_QWEN_MODEL

try:
    from ..provider_registry import (
        PROVIDERS, get_provider, list_providers, get_model_config,
        validate_api_key, get_models_for_backend, get_realtime_mode
    )
except ImportError:
    from provider_registry import (
        PROVIDERS, get_provider, list_providers, get_model_config,
        validate_api_key, get_models_for_backend, get_realtime_mode
    )

try:
    from ..realtime_protocols import resolve_protocol
except ImportError:
    from realtime_protocols import resolve_protocol

try:
    from ..credential_manager import save_credential, get_credential, mask_api_key
except ImportError:
    from credential_manager import save_credential, get_credential, mask_api_key

try:
    from ..output_control import (
        log_info, log_success, log_warning, log_error, log_debug,
        run_command, run_sudo_command
    )
except ImportError:
    from output_control import (
        log_info, log_success, log_warning, log_error, log_debug,
        run_command, run_sudo_command
    )

from ._shared import (HYPRWHSPR_ROOT, USER_HOME,
                      _check_mise_active, _check_python_compatibility,
                      _accessibility_bridge_enabled,
                      _is_gnome_or_mutter_session, _is_kde_plasma_session,
                      _is_x11_session)
from .bindings import LABELS as COMPOSITOR_LABELS, detect_compositor, setup_compositor_binding
from .config import setup_config
from .install import _hypr_config_dir, _hyprland_uses_lua, _setup_hyprland_bindings
from .keyboard import _run_keyboard_selection
from .maintenance import _cleanup_backend, _detect_current_backend
from .mic_osd import (_check_mic_osd_availability, mic_osd_enable,
                      mic_osd_disable)
from .models import (MULTILINGUAL_MODELS, ENGLISH_ONLY_MODELS,
                     FASTER_WHISPER_MODELS)
from .noctalia import _noctalia_detected, setup_noctalia
from .setup_finish import Remaining, ensure_model, start_service, validate, report, shortcut_label
from .waybar import setup_waybar



# ==================== Setup Command ====================

def _load_existing_setup_config() -> dict:
    """Return current config settings (merged over defaults) for seeding setup
    prompt defaults, or {} when no config exists yet / on any error."""
    try:
        if CONFIG_FILE.exists():
            return ConfigManager().get_all_settings()
    except Exception:
        pass
    return {}


def _bool_default(cfg: dict, key: str, fallback: bool) -> bool:
    """Default for a Confirm prompt: the stored bool, else `fallback`."""
    val = cfg.get(key, fallback)
    return val if isinstance(val, bool) else fallback


def _prompt_tray_icon(cfg: dict, bar_chosen: bool, express: bool = False) -> Optional[bool]:
    """Offer the tray icon when no bar integration was chosen; None leaves it as is."""
    if bar_chosen:
        return None
    if express:
        return _bool_default(cfg, 'tray_icon_enabled', True)
    print("\nA tray icon shows state and a record/model menu in any system tray")
    print("(KDE, XFCE, Waybar's tray, GNOME with AppIndicator).")
    return Confirm.ask("Show a system tray icon?", default=_bool_default(cfg, 'tray_icon_enabled', True))


def _atspi_package_hint() -> str:
    """Distro-appropriate package names for the AT-SPI Python bindings."""
    if Path('/etc/debian_version').exists():
        return "python3-gi gir1.2-atspi-2.0 at-spi2-core"
    if Path('/etc/fedora-release').exists():
        return "python3-gobject at-spi2-core"
    if Path('/etc/os-release').exists() and 'suse' in Path('/etc/os-release').read_text(encoding='utf-8').lower():
        return "python3-gobject typelib-1_0-Atspi-2_0 at-spi2-core"
    return "python-gobject at-spi2-core (Arch naming)"


def _check_atspi_availability() -> bool:
    """True when the service Python can import the AT-SPI bindings.

    Mirrors the probe in TextInjector._get_active_window_info(): the bindings are
    loaded in a child process because dbind can abort the interpreter outright when
    the accessibility bus is missing.
    """
    check_code = (
        "import gi; gi.require_version('Atspi', '2.0'); "
        "from gi.repository import Atspi"
    )
    venv_python = VENV_DIR / 'bin' / 'python'
    interpreter = str(venv_python) if venv_python.exists() else sys.executable
    try:
        result = subprocess.run(
            [interpreter, '-c', check_code],
            check=False, capture_output=True, text=True, timeout=10,
        )
        return result.returncode == 0
    except Exception:
        return False


def _offer_accessibility_bridge(desktop: str, desktop_is_gnome: bool = True) -> bool:
    """Offer to enable the AT-SPI accessibility bridge for paste-shortcut detection.

    GNOME and KDE both run native-Wayland windows that no compositor IPC of ours can
    see, so `_get_active_window_info()` falls back to AT-SPI. That probe only sees
    applications when the bridge is on; without it every terminal is mistaken for a
    GUI app and paste falls back to Ctrl+V.

    `desktop_is_gnome` selects the enable mechanism, not the wording — the two
    desktops expose the same setting through different front ends.

    Returns True only when the bridge is actually enabled, so the caller can still
    offer the `paste_mode` fallback to anyone who declines or lacks the bindings.
    """
    # The bindings gate everything below: without them the probe in
    # TextInjector._get_active_window_info() exits on `import gi` no matter what
    # the bridge property says, so this must be tested before reporting success.
    if not _check_atspi_availability():
        print(f"\n{desktop} auto-picks the paste shortcut per app (terminal vs. GUI) via")
        print("the accessibility bridge, which needs the AT-SPI Python bindings.")
        print(f"\nNote: AT-SPI Python bindings not found. Install: {_atspi_package_hint()}")
        print("Window detection stays unavailable until they are installed.")
        return False

    # Re-running setup on a machine that already has the bridge on must not end up
    # warning that window detection is unavailable, so report it as enabled and
    # skip a prompt that has nothing left to do.
    if _accessibility_bridge_enabled() is True:
        print(f"\n{desktop} accessibility bridge: already enabled "
              "(paste shortcuts are auto-detected per app).")
        return True

    print(f"\n{desktop} can auto-pick the paste shortcut per app (terminal vs. GUI) via the")
    print("accessibility bridge. Without it, paste falls back to Ctrl+V (wrong in terminals).")

    if not Confirm.ask(
        "Enable the accessibility bridge for automatic paste-shortcut detection?",
        default=True,
    ):
        return False

    # GNOME's own knob is the gsettings key (it is what the session honours, and
    # persists across relogin). KDE ships no such schema — even where `gsettings`
    # is installed for GTK apps, org.gnome.desktop.interface may be absent — so
    # write the org.a11y.Status property the bridge actually reads.
    if desktop_is_gnome and shutil.which('gsettings'):
        enable_cmd = ['gsettings', 'set', 'org.gnome.desktop.interface',
                      'toolkit-accessibility', 'true']
        revert_hint = "gsettings set org.gnome.desktop.interface toolkit-accessibility false"
    elif shutil.which('busctl'):
        enable_cmd = ['busctl', '--user', 'set-property', 'org.a11y.Bus',
                      '/org/a11y/bus', 'org.a11y.Status', 'IsEnabled', 'b', 'true']
        revert_hint = ("busctl --user set-property org.a11y.Bus /org/a11y/bus "
                       "org.a11y.Status IsEnabled b false")
    else:
        print("Neither 'gsettings' nor 'busctl' found — cannot enable it automatically.")
        return False

    result = run_command(enable_cmd, check=False)
    if result.returncode == 0:
        print(f"Enabled (revert: {revert_hint}).")
        print("Apps started before this may need a restart to be detected.")
        return True

    print("Could not enable it automatically — run this manually:")
    print(f"  {' '.join(enable_cmd)}")
    return False


def _choice_default(value, ordered_values, fallback: str) -> str:
    """1-based choice string for `value` within `ordered_values`, else `fallback`."""
    try:
        return str(ordered_values.index(value) + 1)
    except (ValueError, AttributeError):
        return fallback


# Reverse of the menu inside _prompt_backend_selection: name -> choice.
# Every Whisper engine, including the hidden whisper.cpp CPU/CUDA ones, lands on Whisper.
_BACKEND_CHOICE = {
    'onnx-asr': '1', 'parakeet-cpp': '1',
    'faster-whisper': '2', 'pywhispercpp': '2', 'cpu': '2', 'nvidia': '2', 'vulkan': '2',
    'cohere-transcribe': '3', 'qwen3-asr': '4', 'rest-api': '5', 'realtime-ws': '6',
}
_WHISPER_BACKENDS = ('faster-whisper', 'pywhispercpp', 'cpu', 'nvidia', 'vulkan')
_CLOUD_BACKENDS = ('rest-api', 'remote', 'realtime-ws')


def _prompt_parakeet_selection(existing_cfg, current_backend):
    """One Parakeet menu: model and engine together. Returns (backend, onnx_model)."""
    current_model = resolve_model(existing_cfg or {})[0]
    options = [
        ('onnx-asr', DEFAULT_ONNX_MODEL, 'Parakeet v3      ONNX · default'),
        ('onnx-asr', 'orukeet', 'Orukeet          ONNX · faster, most accurate'),
        ('parakeet-cpp', None, 'Parakeet.cpp     CPU/Vulkan · fastest'),
    ]
    choices = ['1', '2', '3']
    if current_backend == 'parakeet-cpp':
        default = '3'
    elif current_backend == 'onnx-asr' and current_model == 'orukeet':
        default = '2'
    elif current_backend == 'onnx-asr' and current_model != DEFAULT_ONNX_MODEL:
        # A hand-set onnx_asr_model survives Enter.
        print(f"  Enter keeps: {current_model}")
        choices, default = [''] + choices, ''
    else:
        default = '1'
    for i, (_, _, label) in enumerate(options, 1):
        print(f"  [{i}] {label}")
    choice = Prompt.ask("Select Parakeet", choices=choices, default=default)
    if not choice:
        return 'onnx-asr', current_model
    backend, model, _ = options[int(choice) - 1]
    return backend, model


_COHERE_OPTIONS = (
    ('2.0-nano', f"2.0 Nano    {COHERE_MODELS['2.0-nano'][3]} download · 1.5 GB VRAM or up to 3.4 GB RAM · 5.2% word errors"),
    ('2.0', f"2.0         {COHERE_MODELS['2.0'][3]} download · 5 GB VRAM or up to 13 GB RAM · 4.4% word errors"),
)


def _cohere_auto_pick(cfg):
    """(model, reason) that auto resolves to on this machine."""
    settings = types.SimpleNamespace(get_setting=lambda key, default=None: (cfg or {}).get(key, default))
    return choose_cohere_model(settings, 'auto')


def _prompt_cohere_selection(existing_cfg):
    """Cohere model menu. Returns (backend, model setting)."""
    current = _configured_model('cohere-transcribe', existing_cfg)
    pick, reason = _cohere_auto_pick(existing_cfg)
    options = (('auto', f"Auto        {COHERE_MODELS[pick][2]} here · {reason}"),) + _COHERE_OPTIONS
    keys = [key for key, _ in options]
    for i, (_, label) in enumerate(options, 1):
        print(f"  [{i}] {label}")
    choice = Prompt.ask("Select Cohere model", choices=[str(i) for i in range(1, len(keys) + 1)],
                        default=_choice_default(current, keys, '1'))
    return 'cohere-transcribe', keys[int(choice) - 1]


def _cohere_summary(setting, cfg=None):
    if setting in COHERE_MODELS:
        _, _, label, size = COHERE_MODELS[setting]
        return f"Cohere {label} ({size})"
    pick, reason = _cohere_auto_pick(cfg)
    return f"Cohere auto · {COHERE_MODELS[pick][2]} · {reason}"


def _configured_model(backend, cfg):
    """The model setting a backend's sub-menu edits, or None."""
    cfg = cfg or {}
    if backend == 'onnx-asr':
        return resolve_model(cfg)[0]
    if backend == 'cohere-transcribe':
        return cfg.get('cohere_transcribe_model') or 'auto'
    return None


def _resolve_whisper_engine(current_backend):
    """Keep an installed Whisper engine; else faster-whisper, or whisper.cpp for AMD/Intel."""
    if current_backend in _WHISPER_BACKENDS:
        return 'cpu' if current_backend == 'pywhispercpp' else current_backend
    # Lazy: detection may install vulkan-tools, so it runs only when Whisper is picked.
    try:
        from ..backend_installer import detect_gpu_type
    except ImportError:
        from backend_installer import detect_gpu_type
    return 'vulkan' if detect_gpu_type() == 'vulkan' else 'faster-whisper'


def _prompt_backend_selection(existing_cfg: Optional[dict] = None):
    """Prompt for a backend. Returns (backend, cleanup_venv, wants_reinstall, model_choice)."""
    current_backend = _detect_current_backend(existing_cfg)

    print("\n" + "="*60)
    print("Backend Selection")
    print("="*60)

    if current_backend:
        print(f"\nCurrent backend: {BACKEND_DISPLAY_NAMES.get(current_backend, current_backend)}")
    else:
        print("\nNo backend currently configured.")

    print("\nLocal:")
    print("  [1] NVIDIA Parakeet V3   fast · CPU/GPU · 25 European languages")
    print("  [2] OpenAI Whisper       99 languages · translation")
    print("  [3] Cohere Transcribe-2  14 languages · CPU/NVIDIA")
    print("  [4] Qwen3-ASR            Chinese · Japanese · Korean · experimental")
    print("Cloud:")
    print("  [5] REST API             OpenAI · Groq · Cohere · ElevenLabs · AssemblyAI · self-hosted")
    print("  [6] Realtime WS          OpenAI · Gemini · ElevenLabs · Deepgram · self-hosted")
    print()

    # Seed the default with the installed backend, else the configured one, so
    # a re-run keeps it on Enter.
    default_src = current_backend
    if not default_src:
        try:
            default_src = (
                existing_cfg.get('transcription_backend')
                if existing_cfg is not None
                else ConfigManager(verbose=False).get_setting('transcription_backend', None)
            )
        except Exception:
            default_src = None
    default_backend_choice = (_BACKEND_CHOICE.get(normalize_backend(default_src), '1')
                              if default_src else '1')
    if current_backend:
        current_backend = normalize_backend(current_backend)

    while True:
        try:
            choice = Prompt.ask("Select backend", choices=['1', '2', '3', '4', '5', '6'],
                                default=default_backend_choice)
            model_choice = None
            if choice == '1':
                selected, model_choice = _prompt_parakeet_selection(existing_cfg, current_backend)
            elif choice == '2':
                selected = _resolve_whisper_engine(current_backend)
                print(f"  Engine: {BACKEND_DISPLAY_NAMES.get(selected, selected)}")
            elif choice == '3':
                selected, model_choice = _prompt_cohere_selection(existing_cfg)
            else:
                selected = {'4': 'qwen3-asr', '5': 'rest-api', '6': 'realtime-ws'}[choice]

            switching_local_backends = False
            if current_backend and current_backend != selected:
                print(f"\nSwitching from {BACKEND_DISPLAY_NAMES.get(current_backend, current_backend)}"
                      f" to {BACKEND_DISPLAY_NAMES.get(selected, selected)}.")
                if current_backend not in _CLOUD_BACKENDS and selected not in _CLOUD_BACKENDS:
                    switching_local_backends = True
                elif selected in _CLOUD_BACKENDS:
                    cleanup_venv = Confirm.ask("Remove the local venv to free space?", default=False)
                    return (selected, cleanup_venv, False, None)

            if (current_backend == selected and selected in LOCAL_INSTALL_BACKENDS
                    and dependencies_changed_since_setup(selected)):
                print(f"\n{BACKEND_DISPLAY_NAMES.get(selected, selected)} needs an update.")
                return (selected, False, True, model_choice)
            if current_backend == selected and selected in LOCAL_INSTALL_BACKENDS:
                # Picking another model is a model change, not a reinstall.
                if (model_choice is not None
                        and model_choice != _configured_model(selected, existing_cfg)):
                    return (selected, False, False, model_choice)
                print(f"\n{BACKEND_DISPLAY_NAMES.get(selected, selected)} is already installed.")
                if not Confirm.ask("Reinstall backend?", default=False):
                    return (selected, False, False, model_choice)
            elif current_backend == selected and selected in _CLOUD_BACKENDS:
                print(f"\n{BACKEND_DISPLAY_NAMES.get(selected, selected)} is already configured.")
                if not Confirm.ask("Reconfigure backend?", default=False):
                    return (selected, False, False, None)

            print(f"\n✓ Selected: {BACKEND_DISPLAY_NAMES.get(selected, selected)}")
            # Reinstalling or switching local backends rebuilds a clean venv.
            wants_reinstall = (current_backend == selected) or switching_local_backends
            return (selected, False, wants_reinstall, model_choice)
        except KeyboardInterrupt:
            print("\n\nCancelled by user.")
            raise
        except (ValueError, IndexError):
            print("\nInvalid selection. Please try again.")
            continue


def _prompt_model_selection(current_model: Optional[str] = None):
    """Prompt user for model selection"""
    print("\n" + "="*60)
    print("Model Selection")
    print("="*60)
    print("\nChoose your default Whisper model:")
    print()
    print("Multilingual models (support all languages, auto-detect):")
    for i, (model, desc) in enumerate(MULTILINGUAL_MODELS, 1):
        print(f"  [{i}] {model:15} - {desc}")

    print("\nEnglish-only models (smaller, faster, English only):")
    for i, (model, desc) in enumerate(ENGLISH_ONLY_MODELS, len(MULTILINGUAL_MODELS) + 1):
        print(f"  [{i}] {model:15} - {desc}")
    print()

    all_models = [m[0] for m in MULTILINGUAL_MODELS] + [m[0] for m in ENGLISH_ONLY_MODELS]
    choices = [str(i) for i in range(1, len(all_models) + 1)]
    
    while True:
        try:
            choice = Prompt.ask("Select model", choices=choices,
                                default=_choice_default(current_model, all_models, '2'))
            selected_model = all_models[int(choice) - 1]
            print(f"\n✓ Selected: {selected_model}")
            return selected_model
        except KeyboardInterrupt:
            print("\n\nCancelled by user.")
            raise
        except (ValueError, IndexError):
            print("\nInvalid selection. Please try again.")
            continue


def _prompt_faster_whisper_model_selection(current_model: Optional[str] = None) -> str:
    """Prompt user for faster-whisper model selection"""
    print("\n" + "="*60)
    print("Model Selection")
    print("="*60)
    print("\nChoose a faster-whisper model:")
    print()
    for i, (model_name, size, notes) in enumerate(FASTER_WHISPER_MODELS, 1):
        print(f"  [{i}] {model_name:<22} {size:<10} {notes}")
    print()

    choices = [str(i) for i in range(1, len(FASTER_WHISPER_MODELS) + 1)]
    while True:
        try:
            choice = Prompt.ask("Select model", choices=choices,
                                default=_choice_default(current_model, [m[0] for m in FASTER_WHISPER_MODELS], '2'))
            selected = FASTER_WHISPER_MODELS[int(choice) - 1][0]
            print(f"\n✓ Selected: {selected}")
            return selected
        except KeyboardInterrupt:
            print("\n\nCancelled by user.")
            raise
        except (ValueError, IndexError):
            print("\nInvalid selection. Please try again.")
            continue


# Self-hosted server presets: they only fill in how the server speaks, so a
# server that isn't listed works the same way through the options in the docs.
_SELF_HOSTED_KEYS = (
    'websocket_protocol', 'websocket_sample_rate', 'websocket_session_format', 'websocket_live_text',
)
_REALTIME_SERVER_PRESETS = (
    # (label, blurb, default URL, default model, options)
    ('NeMo-Speech.cpp', 'self-hosted · English · live typing',
     'ws://127.0.0.1:8080/v1/realtime', 'nemotron-speech-streaming-en-0.6b', {
         'websocket_sample_rate': 16000,
         'websocket_session_format': 'flat',
         'websocket_live_text': 'append_only',
     }),
    ('Phonon', 'self-hosted · English', '', 'phonon-2', {'websocket_protocol': 'phonon'}),
    ('Other server', 'any OpenAI Realtime-compatible endpoint', '', '', {}),
)

# Self-hosted REST server presets. 'language' asks for a language code and
# saves it, for servers that need one (Cohere Transcribe returns nothing for
# short clips without it). Unlisted servers use "Customize your own backend".
_REST_SERVER_PRESETS = (
    # (label, blurb, default URL, default model, options)
    ('Cohere Transcribe on vLLM', 'self-hosted · 14 languages · Nano or 2.0',
     'http://127.0.0.1:8000/v1/audio/transcriptions', 'CohereLabs/cohere-transcribe-2.0-nano-vllm',
     {'language': True}),
)


def _warn_recording_mode_conflict(provider_id, custom_config, recording_mode):
    """Warn when a one-stream-per-recording protocol meets a mode that commits mid-recording."""
    if recording_mode not in ('continuous', 'long_form'):
        return
    try:
        protocol = resolve_protocol(provider_id, (custom_config or {}).get('websocket_protocol'))
    except ValueError:
        return
    if not protocol.per_recording_session:
        return
    provider = get_provider(provider_id) if provider_id != 'custom' else None
    name = provider['name'] if provider else protocol.id
    log_warning(f"{name} can't run {recording_mode}; use toggle, push_to_talk or auto")


def _prompt_realtime_provider_model_selection():
    """
    Prompt user for realtime provider and model selection in one flat list.

    Returns:
        Tuple of (provider_id, model_id, api_key, custom_config) or None if cancelled.
        custom_config contains websocket_url for custom WebSocket endpoints.
    """
    print("\n" + "="*60)
    print("Realtime Provider and Model Selection")
    print("="*60)
    print("\nChoose a realtime WebSocket provider and model:")
    print()

    realtime_options = []
    for provider_id, provider in PROVIDERS.items():
        if not provider.get('websocket_endpoint'):
            continue

        for model_id, model_data in get_models_for_backend(provider_id, 'realtime-ws').items():
            realtime_options.append((provider_id, provider, model_id, model_data))
            print(
                f"  [{len(realtime_options)}] "
                f"{provider['name']}: {model_data['name']} - {model_data['description']}"
            )

    first_server = len(realtime_options) + 1
    for offset, (label, blurb, *_rest) in enumerate(_REALTIME_SERVER_PRESETS):
        print(f"  [{first_server + offset}] {label} - {blurb}")
    print()

    choices = [str(i) for i in range(1, first_server + len(_REALTIME_SERVER_PRESETS))]

    while True:
        try:
            choice = Prompt.ask("Select provider and model", choices=choices, default='1')
            choice_num = int(choice)

            if choice_num >= first_server:
                label, _blurb, default_url, default_model, preset = _REALTIME_SERVER_PRESETS[choice_num - first_server]
                print(f"\n✓ Selected: {label}")

                websocket_url = Prompt.ask("WebSocket URL", default=default_url or None)
                if not websocket_url:
                    log_error("A WebSocket URL is required")
                    if not Confirm.ask("Try again?", default=True):
                        return None
                    continue

                if not websocket_url.startswith('wss://') and not websocket_url.startswith('ws://'):
                    log_warning("WebSocket URL should start with wss:// or ws://")
                    if not Confirm.ask("Continue anyway?", default=True):
                        continue

                model_id = Prompt.ask("Model", default=default_model or None)
                if not model_id:
                    log_error("A model name is required")
                    if not Confirm.ask("Try again?", default=True):
                        return None
                    continue

                api_key = None
                if Confirm.ask("API key? Most self-hosted servers need none", default=False):
                    api_key = getpass.getpass("Enter API key: ")
                    if api_key:
                        save_credential('custom', api_key)

                custom_config = {'websocket_url': websocket_url, **preset}
                if preset.get('websocket_live_text') == 'append_only':
                    custom_config['realtime_live_typing'] = Confirm.ask(
                        "Type words while you speak? (experimental)", default=True)
                return ('custom', model_id, api_key, custom_config)

            provider_id, provider, model_id, model_data = realtime_options[choice_num - 1]
            print(f"\n✓ Selected: {provider['name']}: {model_data['name']}")

            existing_key = get_credential(provider_id)
            if existing_key:
                masked = mask_api_key(existing_key)
                print(f"\nFound existing API key: {masked}")
                use_existing = Confirm.ask("Use existing API key?", default=True)
                if use_existing:
                    api_key = existing_key
                else:
                    api_key = getpass.getpass(f"Enter {provider['api_key_description']}: ")
            else:
                api_key = getpass.getpass(f"Enter {provider['api_key_description']}: ")

            is_valid, error_msg = validate_api_key(provider_id, api_key)
            if not is_valid:
                log_warning(f"API key validation: {error_msg}")
                if not Confirm.ask("Continue anyway?", default=True):
                    continue

            if save_credential(provider_id, api_key):
                log_success("API key saved securely")
            else:
                log_warning("Failed to save API key, but continuing with configuration")

            return (provider_id, model_id, api_key, None)

        except KeyboardInterrupt:
            print("\n\nCancelled by user.")
            raise
        except (ValueError, IndexError):
            print("\nInvalid selection. Please try again.")
            continue


def _prompt_rest_server_preset(preset):
    """
    Prompt for a self-hosted REST server preset.

    Returns:
        Tuple of (provider_id, model_id, api_key, custom_config), or None when
        a required answer is missing.
    """
    label, _blurb, default_url, default_model, options = preset
    print(f"\n✓ Selected: {label}")

    endpoint_url = Prompt.ask("Endpoint URL", default=default_url or None)
    if not endpoint_url:
        log_error("An endpoint URL is required")
        return None
    if not endpoint_url.startswith('http://') and not endpoint_url.startswith('https://'):
        log_warning("URL should start with http:// or https://")
        if not Confirm.ask("Continue anyway?", default=True):
            return None

    print("\nModel name as the server serves it (its --served-model-name, if set)")
    model_name = Prompt.ask("Model", default=default_model or None)
    if not model_name:
        log_error("A model name is required")
        return None

    api_key = None
    existing_key = get_credential('custom')
    if existing_key:
        print(f"\nFound existing API key: {mask_api_key(existing_key)}")
        if Confirm.ask("Use existing API key?", default=True):
            api_key = existing_key
    if not api_key and Confirm.ask("API key? Needed if the server or a proxy in front of it checks one",
                                   default=False):
        api_key = getpass.getpass("Enter API key: ")
        if api_key:
            save_credential('custom', api_key)

    custom_config = {'endpoint': endpoint_url, 'headers': {}, 'body': {'model': model_name}}
    if options.get('language'):
        print("\nThis server needs a language code (en, fr, de, ...); short clips come back empty without one.")
        custom_config['language'] = Prompt.ask("Language", default='en')
    return ('custom', model_name, api_key or None, custom_config)


def _prompt_remote_provider_selection(filter_realtime: bool = False):
    """
    Prompt user for remote provider and model selection.
    
    Args:
        filter_realtime: If True, only show realtime-compatible models (for realtime-ws backend)
    
    Returns:
        Tuple of (provider_id, model_id, api_key, custom_config) or None if cancelled.
        custom_config is a dict with custom endpoint/headers/body if custom backend selected.
    """
    print("\n" + "="*60)
    print("Remote Provider Selection")
    print("="*60)
    print("\nChoose a cloud transcription provider:")
    print()
    
    # Build provider list
    all_providers_list = list_providers()
    
    # Filter providers if this is for realtime-ws (only show providers with websocket_endpoint)
    if filter_realtime:
        providers_list = []
        for provider_id, provider_name, _model_ids in all_providers_list:
            provider = get_provider(provider_id)
            if not (provider and provider.get('websocket_endpoint')):
                continue

            # Only show providers that have realtime-capable models
            realtime_model_ids = list(get_models_for_backend(provider_id, 'realtime-ws'))
            if realtime_model_ids:
                providers_list.append((provider_id, provider_name, realtime_model_ids))
    else:
        # REST providers: only include providers offering at least one REST model
        providers_list = []
        for provider_id, provider_name, _model_ids in all_providers_list:
            visible_model_ids = list(get_models_for_backend(provider_id, 'rest-api'))
            if visible_model_ids:
                providers_list.append((provider_id, provider_name, visible_model_ids))
    
    provider_choices = []
    
    for i, (provider_id, provider_name, model_ids) in enumerate(providers_list, 1):
        model_list = ', '.join(model_ids)
        print(f"  [{i}] {provider_name} ({model_list})")
        provider_choices.append((str(i), provider_id))
    
    # Self-hosted presets and the custom backend are REST-only
    server_presets = () if filter_realtime else _REST_SERVER_PRESETS
    first_server = len(providers_list) + 1
    for offset, (label, blurb, *_rest) in enumerate(server_presets):
        print(f"  [{first_server + offset}] {label} - {blurb}")
    custom_choice = first_server + len(server_presets)
    print(f"  [{custom_choice}] Customize your own backend")
    provider_choices.append((str(custom_choice), 'custom'))
    
    print()
    
    choices = [str(i) for i in range(1, custom_choice + 1)]
    
    while True:
        try:
            choice = Prompt.ask("Select provider", choices=choices, default='1')
            choice_num = int(choice)
            
            if choice_num <= len(providers_list):
                # Known provider selected
                _, provider_id = provider_choices[choice_num - 1]
                provider = get_provider(provider_id)
                
                # Show models for this provider
                print("\n" + "="*60)
                print(f"{provider['name']} Models")
                print("="*60)
                print()
                
                backend = 'realtime-ws' if filter_realtime else 'rest-api'
                model_list = []

                for model_id, model_data in get_models_for_backend(provider_id, backend).items():
                    model_list.append((model_id, model_data))
                    print(f"  [{len(model_list)}] {model_data['name']} - {model_data['description']}")
                
                if not model_list:
                    if filter_realtime:
                        print("\n⚠ No realtime-compatible models found for this provider.")
                        if not Confirm.ask("Select a different provider?", default=True):
                            return None
                        continue
                    else:
                        print("\n⚠ No models found for this provider.")
                        if not Confirm.ask("Select a different provider?", default=True):
                            return None
                        continue
                
                print()
                model_choices = [str(i) for i in range(1, len(model_list) + 1)]
                model_choice = Prompt.ask("Select model", choices=model_choices, default='1')
                selected_model_id, selected_model_data = model_list[int(model_choice) - 1]
                
                print(f"\n✓ Selected: {selected_model_data['name']}")
                
                # Check for existing credential
                existing_key = get_credential(provider_id)
                if existing_key:
                    masked = mask_api_key(existing_key)
                    print(f"\nFound existing API key: {masked}")
                    use_existing = Confirm.ask("Use existing API key?", default=True)
                    if use_existing:
                        api_key = existing_key
                    else:
                        # Use getpass for secure password input (masks input, doesn't echo)
                        api_key = getpass.getpass(f"Enter {provider['api_key_description']}: ")
                else:
                    # Use getpass for secure password input (masks input, doesn't echo)
                    api_key = getpass.getpass(f"Enter {provider['api_key_description']}: ")
                
                # Validate API key
                is_valid, error_msg = validate_api_key(provider_id, api_key)
                if not is_valid:
                    log_warning(f"API key validation: {error_msg}")
                    if not Confirm.ask("Continue anyway?", default=True):
                        continue
                
                # Save credential
                if save_credential(provider_id, api_key):
                    log_success("API key saved securely")
                else:
                    log_warning("Failed to save API key, but continuing with configuration")
                
                return (provider_id, selected_model_id, api_key, None)
            
            elif choice_num < custom_choice:
                preset_result = _prompt_rest_server_preset(server_presets[choice_num - first_server])
                if preset_result is None:
                    if not Confirm.ask("Try again?", default=True):
                        return None
                    continue
                return preset_result

            else:
                # Custom backend selected
                print("\n" + "="*60)
                print("Custom Backend Configuration")
                print("="*60)
                print("\nConfigure a custom REST API backend.")
                print()

                endpoint_url = Prompt.ask("Endpoint URL", default="")
                if not endpoint_url:
                    log_error("Endpoint URL is required")
                    if not Confirm.ask("Try again?", default=True):
                        return None
                    continue

                # Validate URL format
                if not endpoint_url.startswith('http://') and not endpoint_url.startswith('https://'):
                    log_warning("URL should start with http:// or https://")
                    if not Confirm.ask("Continue anyway?", default=True):
                        continue

                # Model name - required for REST APIs, optional for WebSocket
                print("\nModel name (required for REST APIs, leave blank for WebSocket)")
                print("Examples: whisper-1, whisper-large-v3, distil-whisper-large-v3-en")
                model_name = Prompt.ask("Model name", default="") or None

                # Optional API key
                api_key = None
                existing_key = get_credential('custom')
                if existing_key:
                    print(f"\nFound existing API key: {mask_api_key(existing_key)}")
                    if Confirm.ask("Use existing API key?", default=True):
                        api_key = existing_key
                if api_key:
                    has_api_key = False
                else:
                    has_api_key = Confirm.ask("Do you have an API key?", default=False)
                if has_api_key:
                    # Use getpass for secure password input (masks input, doesn't echo to terminal)
                    api_key = getpass.getpass("Enter API key: ")
                    # Save as 'custom' provider
                    if api_key:
                        save_credential('custom', api_key)

                # Optional custom headers
                has_headers = Confirm.ask("Add custom HTTP headers?", default=False)
                custom_headers = {}
                if has_headers:
                    headers_json = Prompt.ask("Enter headers as JSON (e.g., {\"authorization\": \"Bearer token\"})", default="{}")
                    try:
                        custom_headers = json.loads(headers_json)
                        if not isinstance(custom_headers, dict):
                            log_error("Headers must be a JSON object")
                            custom_headers = {}
                    except json.JSONDecodeError as e:
                        log_error(f"Invalid JSON: {e}")
                        custom_headers = {}

                # Optional additional body fields
                has_body = Confirm.ask("Add additional body fields?", default=False)
                custom_body = {'model': model_name} if model_name else {}
                if has_body:
                    body_json = Prompt.ask("Enter additional body fields as JSON (e.g., {\"language\": \"en\"})", default="{}")
                    try:
                        extra_body = json.loads(body_json)
                        if isinstance(extra_body, dict):
                            custom_body.update(extra_body)
                        else:
                            log_error("Body fields must be a JSON object")
                    except json.JSONDecodeError as e:
                        log_error(f"Invalid JSON: {e}")

                custom_config = {
                    'endpoint': endpoint_url,
                    'headers': custom_headers,
                    'body': custom_body
                }

                return ('custom', model_name, api_key, custom_config)
                
        except KeyboardInterrupt:
            print("\n\nCancelled by user.")
            raise
        except (ValueError, IndexError):
            print("\nInvalid selection. Please try again.")
            continue


def _generate_remote_config(provider_id: str, model_id: Optional[str], api_key: str, custom_config: Optional[dict] = None, backend_type: str = 'rest-api', existing_cfg: Optional[dict] = None) -> dict:
    """
    Generate remote backend configuration based on provider/model selection.
    
    Args:
        provider_id: Provider identifier (e.g., 'openai', 'groq', 'custom')
        model_id: Model identifier (None for custom backends)
        api_key: API key to use
        custom_config: Custom config dict for custom backends
        backend_type: Backend type ('rest-api' or 'realtime-ws')
        existing_cfg: Current config, to keep REST fallbacks for an unchanged endpoint
    
    Returns:
        Configuration dictionary ready to be saved
    """
    if backend_type == 'realtime-ws':
        config = {
            'transcription_backend': 'realtime-ws',
            'websocket_provider': provider_id,
            'websocket_model': model_id
        }
        # setup_config merges into the existing config: write None rather than
        # omit, or a custom URL from an earlier setup overrides the provider's
        # own endpoint.
        config['websocket_url'] = (custom_config or {}).get('websocket_url')
        for key in _SELF_HOSTED_KEYS:
            config[key] = (custom_config or {}).get(key)
        # Asked only for append-only servers; anything else turns it off.
        config['realtime_live_typing'] = bool((custom_config or {}).get('realtime_live_typing'))
        return config
    
    config = {
        'transcription_backend': 'rest-api',
        # Deprecated plaintext key: the backend falls back to it when
        # rest_api_provider is None, so clear it or it reaches this endpoint.
        'rest_api_key': None,
        # setup_config merges into the existing config: a fallback endpoint
        # left from an earlier provider would receive the new provider's
        # credential, so every generated REST config starts with none.
        'rest_fallback_endpoint_urls': [],
    }

    if custom_config:
        # Custom backend
        config['rest_endpoint_url'] = custom_config['endpoint']
        # Store provider identifier instead of API key
        # API key is already saved securely via credential_manager.
        # Written even when empty: setup_config merges into the existing
        # config, and a stale provider would send its key to this endpoint.
        config['rest_api_provider'] = 'custom' if api_key else None
        config['rest_headers'] = custom_config.get('headers') or {}
        config['rest_body'] = custom_config.get('body') or {}
        if custom_config.get('language'):
            config['language'] = custom_config['language']
    else:
        # Known provider
        model_config = get_model_config(provider_id, model_id)
        if not model_config:
            raise ValueError(f"Invalid provider/model combination: {provider_id}/{model_id}")
        
        config['rest_endpoint_url'] = model_config['endpoint']
        # Store provider identifier instead of API key
        # API key is already saved securely via credential_manager
        config['rest_api_provider'] = provider_id
        config['rest_headers'] = {}  # Clear custom headers from an earlier setup
        config['rest_body'] = model_config['body'].copy()

    # Fallbacks are mirrors that get this endpoint's key: keep them only if
    # the endpoint and provider are unchanged.
    existing = existing_cfg or {}
    fallbacks = existing.get('rest_fallback_endpoint_urls') or []
    if (fallbacks and existing.get('rest_endpoint_url') == config['rest_endpoint_url']
            and existing.get('rest_api_provider') == config['rest_api_provider']):
        config['rest_fallback_endpoint_urls'] = list(fallbacks)
    elif fallbacks:
        log_warning("Endpoint changed: fallback endpoints cleared")
    
    return config


def _setup_command_symlink():
    """Offer to create ~/.local/bin/hyprwhspr symlink for git clone installs"""
    if os.environ.get("HYPRWHSPR_GENERATION"):
        return
    # Only relevant for non-package installs (git clones)
    if HYPRWHSPR_ROOT == '/usr/lib/hyprwhspr':
        return  # Package install, symlink not needed

    local_bin = USER_HOME / '.local' / 'bin'
    symlink_path = local_bin / 'hyprwhspr'
    source_path = Path(HYPRWHSPR_ROOT) / 'bin' / 'hyprwhspr'

    # Check if symlink already exists and points to correct location
    if symlink_path.is_symlink():
        try:
            if symlink_path.resolve() == source_path.resolve():
                log_info(f"Command symlink already configured: {symlink_path}")
                return
        except Exception:
            pass

    # Check if there's already a hyprwhspr in PATH that's not our symlink
    existing = shutil.which('hyprwhspr')
    if existing and Path(existing).resolve() != source_path.resolve():
        log_info(f"hyprwhspr already in PATH: {existing}")
        return

    print("\n" + "="*60)
    print("Command Setup")
    print("="*60)
    print(f"\nInstallation detected at: {HYPRWHSPR_ROOT}")
    print(f"Create symlink so 'hyprwhspr' command works from anywhere?")
    print(f"  {symlink_path} -> {source_path}")

    if Confirm.ask("Create command symlink?", default=True):
        try:
            local_bin.mkdir(parents=True, exist_ok=True)
            # Remove existing symlink if it points elsewhere
            if symlink_path.exists() or symlink_path.is_symlink():
                symlink_path.unlink()
            symlink_path.symlink_to(source_path)
            log_success(f"Created symlink: {symlink_path}")

            # Check if ~/.local/bin is in PATH
            path_dirs = os.environ.get('PATH', '').split(':')
            if str(local_bin) not in path_dirs:
                log_warning(f"{local_bin} is not in your PATH")
                log_info("Add this to ~/.bashrc or ~/.zshrc:")
                log_info(f'  export PATH="$HOME/.local/bin:$PATH"')
        except Exception as e:
            log_warning(f"Failed to create symlink: {e}")
            log_info(f"You can create it manually:")
            log_info(f"  ln -sf {source_path} {symlink_path}")


def setup_command(python_path: Optional[str] = None):
    """Interactive full initial setup

    Args:
        python_path: Optional path to Python executable to use for venv creation.
                     If None, auto-detects a compatible Python (3.15 or earlier).
    """
    print("\n" + "="*60)
    print("hyprwhspr setup")
    print("="*60)
    print("\nThis setup will guide you through configuring hyprwhspr.")
    print("Skip any step by answering 'no'.\n")

    if _check_mise_active()[0]:
        log_info('Using the selected interpreter without changing Python manager configuration.')

    # Early Python version compatibility check
    # This warns users upfront if their Python is too new for local ML backends
    if not python_path:  # Only check if user didn't specify a custom Python
        is_compatible, version_str, guidance = _check_python_compatibility()
        if guidance:
            # Either found alternative Python or need to warn user
            if is_compatible:
                log_info(f"Note: {guidance}")
            else:
                print("\n" + "="*60)
                print("Python Version Warning")
                print("="*60)
                log_warning(f"System Python {version_str} detected")
                print()
                print(guidance)
                print()
                if not Confirm.ask("Continue anyway? (Cloud backends will still work)", default=True):
                    log_info("Setup cancelled.")
                    log_info("Install a supported Python using the guidance above, then re-run: hyprwhspr setup")
                    return
                print()

    # Setup command symlink for git clone installs
    _setup_command_symlink()

    # Load the existing config (if any) so each prompt below can default to the
    # current value — re-running setup then keeps settings on Enter.
    existing_cfg = _load_existing_setup_config()
    remaining = Remaining()

    # Step 1: Backend selection (now returns tuple: (backend, cleanup_venv))
    backend_result = _prompt_backend_selection(existing_cfg)
    if not backend_result:
        log_error("Backend selection is required. Exiting.")
        return False
    
    # Handle tuple or string return (backward compatibility)
    model_choice = None
    if isinstance(backend_result, tuple):
        if len(backend_result) == 4:
            backend, cleanup_venv, wants_reinstall, model_choice = backend_result
        elif len(backend_result) == 3:
            backend, cleanup_venv, wants_reinstall = backend_result
        elif len(backend_result) == 2:
            backend, cleanup_venv = backend_result
            wants_reinstall = False
        else:
            backend = backend_result[0]
            cleanup_venv = False
            wants_reinstall = False
    else:
        backend = backend_result
        cleanup_venv = False
        wants_reinstall = False
    
    current_backend = _detect_current_backend(existing_cfg)
    
    # Normalize backends for comparison (handles 'amd' -> 'vulkan' mapping)
    if current_backend:
        current_backend = normalize_backend(current_backend)
    backend_normalized = normalize_backend(backend)
    
    onnx_selection = None
    if backend_normalized == 'onnx-asr':
        onnx_selection = resolve_model(existing_cfg, model_choice)
    cohere_model = model_choice if backend_normalized == 'cohere-transcribe' else None

    # Handle backend switching
    if current_backend and current_backend != backend_normalized and not os.environ.get("HYPRWHSPR_GENERATION"):
        if current_backend not in ['rest-api', 'remote', 'realtime-ws'] and not ({current_backend, backend_normalized} <= {'onnx-asr', 'parakeet-cpp'}):
            # Switching from local to something else
            if not _cleanup_backend(current_backend):
                log_warning("Failed to clean up old backend, continuing anyway...")
        
        
        if cleanup_venv and backend_normalized in ['rest-api', 'remote', 'realtime-ws']:
            # User wants to remove venv when switching to cloud backend
            if VENV_DIR.exists():
                log_info("Removing venv as requested...")
                shutil.rmtree(VENV_DIR)
                log_success("Venv removed")
    
    # Step 1.5: Backend installation (if not cloud backend)
    backend_install_skipped = False
    if backend_normalized not in ['rest-api', 'remote', 'realtime-ws']:
        # Skip installation section if user selected the same backend and declined reinstalling
        if current_backend == backend_normalized and not wants_reinstall:
            # User already said "no" to reinstalling in the selection step, skip installation section
            pass
        else:
            # New backend selected, or user wants to reinstall existing backend
            print("\n" + "="*60)
            print("Backend Installation")
            print("="*60)
            print(f"\n{BACKEND_SUMMARIES.get(backend_normalized, backend_normalized)}")
            print("Downloads can take several minutes.")
            # A yes to "Reinstall backend?" already confirmed this.
            reinstalling = current_backend == backend_normalized
            if not reinstalling and not Confirm.ask("Proceed with backend installation?", default=True):
                log_warning("Skipping backend installation. You can install it later.")
                log_warning("Backend installation is required for local transcription to work.")
                backend_install_skipped = True
                remaining.need('Install the selected backend with: hyprwhspr setup')
            else:
                backend_install_skipped = False

                # Pass force_rebuild=True when reinstalling to ensure clean venv
                # Use normalized backend to ensure 'amd' -> 'vulkan' for new installs
                if not install_backend(backend_normalized, force_rebuild=wants_reinstall,
                                       custom_python=python_path, cohere_model=cohere_model):
                    log_error("Backend installation failed. Setup cannot continue.")
                    return False
                
    
    if onnx_selection and not backend_install_skipped:
        current = resolve_model(existing_cfg) if current_backend == backend_normalized else None
        onnx_selection = prepare_selection(onnx_selection, current)

    # Step 2: Provider/model selection (if REST API backend)
    remote_config = None
    selected_model = None
    faster_whisper_model = None
    if backend_normalized in ['rest-api', 'remote']:
        # Prompt for remote provider selection
        provider_result = _prompt_remote_provider_selection()
        if not provider_result:
            log_error("Provider selection cancelled. Exiting.")
            return False
        
        provider_id, model_id, api_key, custom_config = provider_result
        
        # Generate remote configuration
        try:
            remote_config = _generate_remote_config(provider_id, model_id, api_key, custom_config, backend_type='rest-api',
                                                    existing_cfg=existing_cfg)
            log_success("Remote configuration generated")
        except Exception as e:
            log_error(f"Failed to generate remote configuration: {e}")
            return False
    elif backend_normalized == 'realtime-ws':
        provider_result = _prompt_realtime_provider_model_selection()
        if not provider_result:
            log_error("Provider selection cancelled. Exiting.")
            return False
        
        provider_id, model_id, api_key, custom_config = provider_result
        
        # Generate realtime-ws configuration
        try:
            remote_config = _generate_remote_config(provider_id, model_id, api_key, custom_config, backend_type='realtime-ws')
            log_success("Realtime WebSocket configuration generated")
        except Exception as e:
            log_error(f"Failed to generate realtime configuration: {e}")
            return False
        
        _warn_recording_mode_conflict(provider_id, custom_config,
                                      ConfigManager().get_setting('recording_mode'))
        realtime_mode = get_realtime_mode(provider_id, model_id)
        remote_config['realtime_mode'] = realtime_mode
        if realtime_mode == 'converse':
            log_info("Realtime mode: converse (spoken AI replies)")
        else:
            log_info("Realtime mode: transcribe (speech-to-text)")
    
    # Step 1.4: Ensure venv and base dependencies for cloud backends
    if backend_normalized in ['rest-api', 'remote', 'realtime-ws']:
        print("\n" + "="*60)
        print("Python Environment Setup")
        print("="*60)
        log_info("Ensuring Python virtual environment and dependencies are installed...")
        
        from backend_installer import resolve_dependency_plan, execute_dependency_plan

        try:
            plan = resolve_dependency_plan(backend_normalized, provider_id)
            execute_dependency_plan(plan, custom_python=python_path)
        except Exception as e:
            log_error(f"Failed to install Python dependencies: {e}")
            return False
        log_success("Python dependencies installed and verified")
    
    # Model selection for local backends
    if not backend_install_skipped:
        if backend_normalized not in ['rest-api', 'remote', 'realtime-ws', 'onnx-asr', 'parakeet-cpp', 'faster-whisper', 'cohere-transcribe', 'qwen3-asr']:
            # Local backend - prompt for model selection
            # Other local backends pick or carry their own models.
            selected_model = _prompt_model_selection(current_model=existing_cfg.get('model'))
        elif backend_normalized == 'faster-whisper':
            faster_whisper_model = _prompt_faster_whisper_model_selection(current_model=existing_cfg.get('faster_whisper_model'))
    
    # Recommended settings: every preference below takes the answer Enter would
    # give. Steps that edit files outside hyprwhspr (bars, compositor shortcut,
    # accessibility bridge) still ask.
    print("\n" + "="*60)
    print("Preferences")
    print("="*60)
    print("\nUse your current preferences where available, with defaults for anything new.")
    print("Set up the background service and typing permissions; permissions may ask for your password.")
    print("Bar and desktop shortcut changes are confirmed separately.")
    print("Choose no to review each preference. Change them later with: hyprwhspr setup")
    express = Confirm.ask("Use recommended settings?", default=True)

    def say(*args, **kwargs):
        if not express:
            print(*args, **kwargs)

    def confirm(question, default):
        return default if express else Confirm.ask(question, default=default)

    def choose(question, default, choices=None):
        return default if express else Prompt.ask(question, choices=choices, default=default)

    # Step 3: Bar integration - offer whichever supported shells are detected
    print("\n" + "="*60)
    print("Bar Integration")
    print("="*60)
    waybar_config_path = Path.home() / '.config' / 'waybar' / 'config.jsonc'
    waybar_style_path = Path.home() / '.config' / 'waybar' / 'style.css'
    waybar_installed = waybar_config_path.exists() or waybar_style_path.exists()
    noctalia_installed = _noctalia_detected()

    setup_waybar_choice = False
    setup_noctalia_choice = False
    if waybar_installed:
        print(f"\nWaybar configuration detected at: {waybar_config_path.parent}")
        setup_waybar_choice = Confirm.ask("Configure Waybar integration?", default=True)
    if noctalia_installed:
        print("\nNoctalia shell detected.")
        setup_noctalia_choice = Confirm.ask(
            "Configure Noctalia integration (bar widget + mic-OSD theme sync)?",
            default=True)
    if not waybar_installed and not noctalia_installed:
        print("\nNo supported bar detected (Waybar, Noctalia).")
        setup_waybar_choice = Confirm.ask("Set up Waybar integration anyway?", default=False)
    setup_tray_choice = _prompt_tray_icon(existing_cfg, setup_waybar_choice or setup_noctalia_choice, express)
    
    # Step 3b: Recording status indicator setup
    say("\n" + "="*60)
    say("Recording Status Indicator")
    say("="*60)

    # GNOME/Mutter does not implement the layer-shell protocol the animated
    # overlay needs. There the overlay degrades to a focus-stealing toplevel
    # window that swallows the post-dictation paste keystroke, so recording
    # status is shown as desktop notifications instead (these never take focus).
    is_mutter_session = _is_gnome_or_mutter_session()

    if is_mutter_session:
        say("\nGNOME/Mutter detected. The animated overlay needs the layer-shell")
        say("protocol, which Mutter does not support, so recording status is shown")
        say("as desktop notifications instead (they never steal keyboard focus).")
        say("This needs 'notify-send' (libnotify) — no GTK4/gtk4-layer-shell required.")
        say("Note: ASCII text is typed directly on US layouts; set prefer_clipboard_paste: true")
        say("to route dictation through clipboard managers such as Cliphist or CopyQ.")

        if shutil.which('notify-send') is None:
            if Path('/etc/debian_version').exists():
                notify_pkg = "libnotify-bin"
            elif Path('/etc/fedora-release').exists():
                notify_pkg = "libnotify"
            elif Path('/etc/os-release').exists() and 'suse' in Path('/etc/os-release').read_text(encoding='utf-8').lower():
                notify_pkg = "libnotify-tools"
            else:
                notify_pkg = "libnotify (Arch naming)"
            print(f"\nRecording notifications need 'notify-send'. Install: {notify_pkg}")

        setup_mic_osd_choice = confirm("Show recording status as desktop notifications?", default=_bool_default(existing_cfg, 'mic_osd_enabled', True))
        if setup_mic_osd_choice and shutil.which('notify-send') is None:
            remaining.suggest(f'Install {notify_pkg} for recording notifications.')
    else:
        say("\nShows a visual overlay during recording with animated bars")
        say("and a pulsing indicator. Requires GTK4, PyCairo, and gtk4-layer-shell.")
        say("(On compositors without layer-shell support — e.g. GNOME/Mutter — the")
        say("status automatically falls back to desktop notifications instead.)")

        # Check if dependencies are available using service's Python
        mic_osd_available, mic_osd_reason = _check_mic_osd_availability()
        if not mic_osd_available:
            say(f"\nNote: {mic_osd_reason}")

        if mic_osd_available:
            setup_mic_osd_choice = confirm("Enable mic-osd visualization?", default=_bool_default(existing_cfg, 'mic_osd_enabled', True))
        else:
            # Provide distro-appropriate package names
            if Path('/etc/debian_version').exists():
                pkg_hint = "python3-gi python3-cairo gir1.2-gtk-4.0 gir1.2-gtk4layershell-1.0"
            elif Path('/etc/fedora-release').exists():
                pkg_hint = "python3-gobject python3-cairo gtk4 gtk4-layer-shell"
            elif Path('/etc/os-release').exists() and 'suse' in Path('/etc/os-release').read_text(encoding='utf-8').lower():
                pkg_hint = "python3-gobject python3-pycairo typelib-1_0-Gtk-4_0 (gtk4-layer-shell from community repo)"
            else:
                pkg_hint = "python-gobject python-cairo gtk4 gtk4-layer-shell (Arch naming)"
            print(f"\nRecording overlay dependencies not found. Install: {pkg_hint}")
            setup_mic_osd_choice = confirm("Enable mic-osd anyway (will work after installing deps)?", default=_bool_default(existing_cfg, 'mic_osd_enabled', False))
            if setup_mic_osd_choice:
                remaining.suggest(f'Install recording overlay dependencies: {pkg_hint}')

    # Step 3b-ii: Focused-window detection for paste-shortcut auto-selection.
    # Compositors we can query directly (Hyprland, niri) and XWayland windows need
    # nothing here. GNOME and KDE run native-Wayland windows that only the AT-SPI
    # bridge exposes, so offer to turn it on. This is about paste, not the status
    # indicator, hence its own step outside the branch above.
    # Plasma on X11 already resolves windows through xdotool, so the bridge buys
    # it nothing there.
    # An X11 session resolves windows through xdotool + xprop, so the bridge buys
    # it nothing — but only when both are actually installed. Without them
    # `_get_active_window_info()` falls through to the AT-SPI probe even on X11
    # (it runs whenever DISPLAY is set), so the offer still helps there.
    x11_tools_cover_detection = (
        _is_x11_session()
        and bool(shutil.which('xdotool'))
        and bool(shutil.which('xprop'))
    )
    gnome_needs_bridge = is_mutter_session and not x11_tools_cover_detection
    kde_needs_bridge = _is_kde_plasma_session() and not x11_tools_cover_detection
    a11y_bridge_enabled = False
    if gnome_needs_bridge:
        a11y_bridge_enabled = _offer_accessibility_bridge("GNOME", desktop_is_gnome=True)
    elif kde_needs_bridge:
        a11y_bridge_enabled = _offer_accessibility_bridge("KDE Plasma", desktop_is_gnome=False)

    # Step 3c: Audio ducking setup
    say("\n" + "="*60)
    say("Audio Ducking")
    say("="*60)
    say("\nAutomatically reduces system volume while recording to prevent")
    say("audio interference with your microphone.")

    setup_audio_ducking_choice = confirm("Enable audio ducking?", default=_bool_default(existing_cfg, 'audio_ducking', True))
    audio_ducking_percent = 50  # Default
    audio_ducking_mode = 'duck'
    if setup_audio_ducking_choice:
        say("\nHow should other audio be quieted?")
        say("  duck  = lower the volume of every app (recommended)")
        say("  pause = pause media players (browser, Spotify, mpv) and resume after,")
        say("          then duck whatever has no player controls")
        existing_mode = str(existing_cfg.get('audio_ducking_mode', 'duck')).lower()
        if existing_mode not in ('duck', 'pause'):
            existing_mode = 'duck'
        audio_ducking_mode = choose("Mode", choices=['duck', 'pause'], default=existing_mode)

        if audio_ducking_mode == 'pause':
            # Pause mode still ducks apps without MPRIS controls (PlaybackSuppressor)
            say("\nApps without player controls are lowered instead. By how much?")
        else:
            say("\nHow much to reduce volume BY during recording?")
        say("  50 = reduce to 50% of original (recommended)")
        say("  70 = reduce to 30% of original (aggressive)")
        say("  30 = reduce to 70% of original (subtle)")
        ducking_input = choose("Reduction percentage", default=str(existing_cfg.get('audio_ducking_percent', 50)))
        try:
            audio_ducking_percent = max(0, min(100, int(ducking_input)))
        except ValueError:
            audio_ducking_percent = 50
            log_warning("Invalid input, using default 50%")

    # Step 3d: Hyprland compositor bindings
    # Detect if user is running Hyprland
    is_hyprland_session = os.environ.get('HYPRLAND_INSTANCE_SIGNATURE') is not None
    current_desktop = os.environ.get('XDG_CURRENT_DESKTOP', '').lower()
    hypr_config_dir = _hypr_config_dir()
    hypr_config_exists = any((hypr_config_dir / name).exists() for name in ('hyprland.lua', 'hyprland.conf', 'bindings.conf'))

    # Only show Hyprland section if relevant
    if is_hyprland_session or hypr_config_exists or 'hyprland' in current_desktop:
        print("\n" + "="*60)
        print("Hyprland Compositor Bindings")
        print("="*60)
        print("\nUse Hyprland's native compositor bindings instead of evdev keyboard grabbing.")
        print("Better compatibility with keyboard remappers.")
        print("Requires adding bindings to ~/.config/hypr/hyprland.conf, bindings.conf or hyprland.lua")

        if is_hyprland_session:
            print("\nHyprland session detected.")
            setup_hyprland_choice = Confirm.ask("Configure Hyprland compositor bindings?", default=_bool_default(existing_cfg, 'external_bindings', True))
        elif hypr_config_exists:
            print(f"\nHyprland configuration detected at: {hypr_config_dir}")
            setup_hyprland_choice = Confirm.ask("Configure Hyprland compositor bindings?", default=_bool_default(existing_cfg, 'external_bindings', True))
        else:
            print("\nHyprland configuration not found.")
            setup_hyprland_choice = Confirm.ask("Set up Hyprland compositor bindings anyway?", default=_bool_default(existing_cfg, 'external_bindings', False))
    else:
        # Not a Hyprland system - skip this section entirely
        setup_hyprland_choice = False

    # Step 3d-ii: the same offer for the other compositors setup can configure.
    compositor = None if setup_hyprland_choice else detect_compositor()
    setup_compositor_choice = False
    if compositor:
        label = COMPOSITOR_LABELS[compositor]
        print("\n" + "="*60)
        print(f"{label} Shortcut")
        print("="*60)
        print(f"\nLet {label} own Super+Alt+D instead of reading the keyboard directly.")
        print("No input group, no logout.")
        setup_compositor_choice = Confirm.ask(
            f"Add the shortcut to {label}?",
            default=_bool_default(existing_cfg, 'external_bindings', True))

    # Step 3e: Keyboard device allowlist (which keyboards the shortcut listens to).
    # Gate this so routine setup re-runs do not always show the device table.
    keyboard_cfg = existing_cfg
    current_allowlist = keyboard_cfg.get('keyboard_device_names') or []
    keyboard_allowlist_choice = None
    if not express and Confirm.ask("Configure keyboard allowlist?",
                                   default=not bool(current_allowlist)):
        # Returns names / [] (auto-detect) / None (unchanged). Prints its own header.
        keyboard_allowlist_choice = _run_keyboard_selection(keyboard_cfg)

    # Step 4: Systemd setup
    say("\n" + "="*60)
    say("Systemd Service")
    say("="*60)
    say("\nSystemd user service will run hyprwhspr in the background.")
    say("This will enable/configure:")
    say("  • hyprwhspr.service (main application)")
    setup_systemd_choice = confirm("Set up systemd user service?", default=True)
    
    # Step 5: Permissions setup
    say("\n" + "="*60)
    say("Permissions Setup")
    say("="*60)
    say("\nLets hyprwhspr type for you. Adds you to the input group")
    say("only when the shortcut is read straight from the keyboard.")
    say("Note: Requires sudo access.")
    setup_permissions_choice = confirm("Set up permissions?", default=True)
    
    # Summary
    print("\n" + "="*60)
    print("Setup Summary")
    print("="*60)
    print(f"\nBackend: {backend_normalized}")
    if remote_config:
        if backend_normalized == 'realtime-ws':
            provider_id = remote_config.get('websocket_provider')
            print(f"Provider: {provider_id or 'N/A'}")
            print(f"Model: {remote_config.get('websocket_model', 'N/A')}")
            if remote_config.get('websocket_url'):
                print(f"WebSocket URL: {remote_config['websocket_url']}")
            print("Realtime mode: transcribe (change with: hyprwhspr config edit)")
            if provider_id:
                api_key = get_credential(provider_id)
                if api_key:
                    masked = mask_api_key(api_key)
                    print(f"API Key: {masked}")
                elif provider_id != 'custom':
                    print(f"API Key: not found in credential store for provider {provider_id}")
        else:
            print(f"Endpoint: {remote_config.get('rest_endpoint_url', 'N/A')}")
            if remote_config.get('rest_body'):
                model_name = remote_config['rest_body'].get('model', 'N/A')
                print(f"Model: {model_name}")
            provider_id = remote_config.get('rest_api_provider')
            if provider_id:
                # Retrieve and mask API key for display
                api_key = get_credential(provider_id)
                if api_key:
                    masked = mask_api_key(api_key)
                    print(f"Provider: {provider_id} (API Key: {masked})")
                else:
                    print(f"Provider: {provider_id} (API Key: not found in credential store)")
            # Backward compatibility: check for old rest_api_key
            elif remote_config.get('rest_api_key'):
                api_key = remote_config.get('rest_api_key')
                masked = mask_api_key(api_key)
                print(f"API Key: {masked} (legacy - will be migrated)")
    elif faster_whisper_model:
        print(f"Model: {faster_whisper_model}")
    elif selected_model:
        print(f"Model: {selected_model}")
    elif backend_normalized == 'onnx-asr':
        print(f"Model: {onnx_selection[0]}")
    elif backend_normalized == 'cohere-transcribe':
        print(f"Model: {_cohere_summary(cohere_model or _configured_model(backend_normalized, existing_cfg), existing_cfg)}")
    elif backend_normalized == 'parakeet-cpp':
        print('Model: Parakeet TDT v3 Q8_0 (experimental)')
    elif backend_normalized == 'qwen3-asr':
        print(f"Model: Qwen3-ASR {existing_cfg.get('qwen3_asr_model') or DEFAULT_QWEN_MODEL}")
    print(f"Waybar integration: {'Yes' if setup_waybar_choice else 'No'}")
    if noctalia_installed:
        print(f"Noctalia integration: {'Yes' if setup_noctalia_choice else 'No'}")
    if setup_tray_choice is not None:
        print(f"Tray icon: {'Yes' if setup_tray_choice else 'No'}")
    _status_label = "Recording indicator (notifications)" if is_mutter_session else "Recording indicator"
    if setup_mic_osd_choice and not is_mutter_session and not mic_osd_available:
        print(f"{_status_label}: Yes (enabled, but dependencies missing: {mic_osd_reason})")
    else:
        print(f"{_status_label}: {'Yes' if setup_mic_osd_choice else 'No'}")
    if setup_audio_ducking_choice:
        print(f"Audio ducking: Yes ({audio_ducking_mode} mode, {audio_ducking_percent}% reduction)")
    else:
        print("Audio ducking: No")
    if is_hyprland_session or hypr_config_exists or 'hyprland' in current_desktop:
        print(f"Hyprland shortcut: {'Yes' if setup_hyprland_choice else 'No'}")
    if compositor:
        print(f"{COMPOSITOR_LABELS[compositor]} shortcut: {'Yes' if setup_compositor_choice else 'No'}")
    if keyboard_allowlist_choice:
        print(f"Keyboard allowlist: {', '.join(keyboard_allowlist_choice)}")
    elif keyboard_allowlist_choice == []:
        print("Keyboard allowlist: cleared (auto-detect)")
    if setup_systemd_choice:
        print("Background service: Yes")
    else:
        print("Background service: No")
    print(f"Typing permissions (requires sudo): {'Yes' if setup_permissions_choice else 'No'}")

    # Paste mode detection notice — only shown when auto-detection won't work at runtime.
    # Per-app paste detection: Hyprland uses hyprctl, Niri uses niri msg
    # (NIRI_SOCKET), Sway uses its IPC socket plus ydotool for XWayland apps,
    # and GNOME/KDE use the AT-SPI
    # accessibility bridge (offered above). A pure-Wayland compositor with none of
    # these can't tell terminals from other apps, so terminal paste (Ctrl+Shift+V)
    # isn't auto-selected there.
    from sway_focus import is_sway_session
    _has_sway = is_sway_session()
    _has_hyprctl = bool(shutil.which('hyprctl'))
    _has_niri = bool(shutil.which('niri')) and bool(os.environ.get('NIRI_SOCKET'))
    _has_xdotool = bool(shutil.which('xdotool'))
    # Only an actually-enabled bridge counts as a route: declining the prompt, or
    # missing bindings, leaves the user with no detection and needing the advice.
    _has_a11y_route = a11y_bridge_enabled
    if _has_sway:
        print("\nSway paste checks focus first. If Sway can't confirm it, nothing is pasted.")
        if not shutil.which('ydotool') and not _has_xdotool:
            print("XWayland apps like Steam and Wine need ydotool or xdotool.")
    elif not _has_a11y_route and not _has_hyprctl and not _has_niri and not _has_xdotool:
        print("\nNote: Window detection unavailable on this system (no hyprctl, niri session, or xdotool).")
        print("Paste will default to Ctrl+V, which works in most apps but not terminals.")
        print("If a paste ever lands in the wrong place, you can override the key combo")
        print("with paste_mode — see docs/usage/PASTE.md.")

    print()

    # Final confirmation
    if not Confirm.ask("Proceed with setup?", default=True):
        print("\nSetup cancelled.")
        return
    
    print("\n" + "="*60)
    print("Running Setup")
    print("="*60 + "\n")
    
    # Execute selected steps
    try:
        # Step 1: Config
        if onnx_selection:
            save_selection(ConfigManager(), onnx_selection)
        elif remote_config:
            setup_config(backend=backend_normalized, remote_config=remote_config)
        else:
            setup_config(backend=backend_normalized, model=selected_model)
        if faster_whisper_model or cohere_model:
            config = ConfigManager()
            if faster_whisper_model:
                config.set_setting('faster_whisper_model', faster_whisper_model)
            if cohere_model:
                config.set_setting('cohere_transcribe_model', cohere_model)
            config.save_config()
        
        # Step 2: Bar integration
        if setup_waybar_choice:
            if setup_waybar('install') is False:
                remaining.suggest('Finish Waybar integration using the instructions above.')
        else:
            log_info("Skipping Waybar integration")
        if setup_noctalia_choice:
            if setup_noctalia('install') is False:
                remaining.suggest('Finish Noctalia integration using the instructions above.')
        elif noctalia_installed:
            log_info("Skipping Noctalia integration")
        if setup_tray_choice is not None:
            traycfg = ConfigManager()
            traycfg.set_setting('tray_icon_enabled', setup_tray_choice)
            traycfg.save_config()
            log_info(f"Tray icon {'enabled' if setup_tray_choice else 'disabled'}")
        
        # Step 2b: Mic-OSD
        if setup_mic_osd_choice:
            mic_osd_enable()
            if not is_mutter_session and not mic_osd_available:
                log_warning(f"Mic-OSD is enabled but unavailable until dependencies are installed: {mic_osd_reason}")
        else:
            mic_osd_disable()
            log_info("Mic-OSD visualization disabled")

        # Step 2c: Audio ducking
        config = ConfigManager()
        config.set_setting('audio_ducking', setup_audio_ducking_choice)
        if setup_audio_ducking_choice:
            config.set_setting('audio_ducking_mode', audio_ducking_mode)
            config.set_setting('audio_ducking_percent', audio_ducking_percent)
            log_success(f"Audio ducking enabled ({audio_ducking_mode} mode, {audio_ducking_percent}% reduction)")
        else:
            log_info("Audio ducking disabled")
        config.save_config()

        # Step 2c-kb: Keyboard device allowlist
        if keyboard_allowlist_choice is not None:
            kbcfg = ConfigManager()
            kbcfg.set_setting('keyboard_device_names', keyboard_allowlist_choice or None)
            kbcfg.save_config()
            if keyboard_allowlist_choice:
                log_success(f"Keyboard allowlist set ({len(keyboard_allowlist_choice)} device(s))")
            else:
                log_info("Keyboard allowlist cleared — using auto-detection")
            if not setup_systemd_choice:
                log_info("Restart hyprwhspr to apply: systemctl --user restart hyprwhspr.service")

        # Step 2d: Hyprland compositor bindings
        if setup_hyprland_choice:
            print("\n" + "="*60)
            print("Hyprland Compositor Bindings")
            print("="*60)
            # Update config to use Hyprland bindings
            config = ConfigManager()
            config.set_setting('external_bindings', True)
            config.set_setting('grab_keys', False)
            config.save_config()
            log_success("Configuration updated for Hyprland compositor bindings")
            
            # Add bindings to Hyprland config file
            if _setup_hyprland_bindings():
                log_success("Hyprland bindings added to config file")
            elif _hyprland_uses_lua():
                remaining.suggest('Add the Hyprland shortcut shown above to your Lua config.')
            else:
                log_warning("Could not add Hyprland bindings automatically")
                log_warning("See README for manual setup instructions")
                remaining.suggest('Add your Hyprland shortcut; see the Hotkeys guide.')
        elif setup_compositor_choice:
            # Only a binding that is really in place may switch evdev off.
            if setup_compositor_binding(compositor):
                config = ConfigManager()
                config.set_setting('external_bindings', True)
                config.set_setting('grab_keys', False)
                config.save_config()
            else:
                log_info("Keeping the keyboard shortcut until the binding is added")
                remaining.suggest(f'Add the {COMPOSITOR_LABELS[compositor]} shortcut using the instructions above.')
        else:
            log_info("Skipping compositor bindings setup")
        
        # The model must be in place before the service loads it.
        model_ready = ensure_model(backend_normalized, faster_whisper_model or selected_model or cohere_model,
                                   remaining)

        # Step 3: Systemd
        start_service(setup_systemd_choice, model_ready, remaining)

        # Step 4: Permissions
        relogin_needed = False
        if setup_permissions_choice:
            # A compositor binding needs no keyboard access, so no group.
            relogin_needed = setup_permissions(
                need_input_group=not ConfigManager().get_setting('external_bindings', False),
                issues=remaining.required)
        else:
            log_info("Skipping permissions setup")
        
        # Step 6: Validation
        validate(remaining)

        if relogin_needed:
            remaining.suggest('Log out and back in so the keyboard shortcut can use your new group.')
        config = ConfigManager()
        if not report(remaining, service_requested=setup_systemd_choice,
                      shortcut=shortcut_label(config)):
            return False

    except KeyboardInterrupt:
        print("\n\nSetup interrupted by user.")
        log_info("Partial setup completed. You can resume by running 'hyprwhspr setup' again.")
        sys.exit(1)
    except Exception as e:
        log_error(f"Setup failed: {e}")
        log_debug(f"Full error traceback: {sys.exc_info()}")
        log_info("You can try running 'hyprwhspr backend repair' to fix issues, or 'hyprwhspr state reset' to start fresh.")
        sys.exit(1)

# ==================== Permissions Setup ====================

UINPUT_RULE_CONTENT = '# Allow members of the input group to access uinput device\nKERNEL=="uinput", GROUP="input", MODE="0660"\n'
# uaccess grants the active session an ACL on the next device event, so typing
# works with no group and no logout. systemd applies it in 73-seat-late.rules;
# the file must sort before that. The group rule above stays as the fallback
# for sessions logind does not consider active.
UACCESS_RULE_PATH = Path('/etc/udev/rules.d/70-hyprwhspr-uinput.rules')
UACCESS_RULE_CONTENT = '# Let the active session use uinput without a group\nKERNEL=="uinput", SUBSYSTEM=="misc", TAG+="uaccess", OPTIONS+="static_node=uinput"\n'


def _select_uinput_rule(rules_dir=Path('/etc/udev/rules.d')):
    """Adopt only the exact historical generated rule; preserve unrelated rules."""
    legacy = rules_dir / '99-uinput.rules'
    modern = rules_dir / '99-hyprwhspr-uinput.rules'
    try:
        if legacy.is_symlink() or not legacy.is_file() or legacy.read_text(encoding='utf-8') != UINPUT_RULE_CONTENT:
            return modern
    except (OSError, UnicodeError) as exc:
        log_warning(f'Could not inspect legacy uinput rule: {legacy}: {exc}; leaving it unchanged')
        return modern
    # Both managed and unmanaged uninstalls read this receipt, so it is recorded
    # either way; only 'added' decides whether removal may touch the file.
    try:
        try:
            from ..managed_install import record_ownership, digest
        except ImportError:
            from managed_install import record_ownership, digest
        if not record_ownership('permission', {'kind': 'rule', 'path': str(legacy), 'added': False,
                                               'adopted_legacy': True, 'sha256': digest(legacy)}):
            raise record_ownership.last_error
    except (OSError, ValueError, TypeError, ImportError) as exc:
        log_warning(f'Could not record existing uinput rule ownership: {legacy}: {exc}; preserving it')
    log_info(f'Recognized pre-existing uinput rule: {legacy}; no duplicate rule needed')
    return legacy


def _input_group_state(username):
    """(member on record, active in this process); None where it cannot be told."""
    import grp
    import pwd
    try:
        gid = grp.getgrnam('input').gr_gid
    except KeyError:
        log_warning('Could not establish prior membership in input; preserving permission ownership uncertainty')
        return None, None
    active = gid in os.getgroups() or gid == os.getegid()
    try:
        primary_gid = pwd.getpwnam(username).pw_gid
        return gid in set(os.getgrouplist(username, primary_gid)) | {primary_gid}, active
    except (KeyError, OSError) as exc:
        log_warning(f'Could not inspect prior groups for {username}: {exc}; continuing without claiming group ownership')
        return None, active


def _write_udev_rule(path, content) -> bool:
    """Create a rule file and record that this install added it."""
    result = run_sudo_command(['tee', str(path)], input_data=content.encode(), check=False)
    if result.returncode != 0:
        log_warning(f"Failed to create udev rule (exit code {result.returncode})")
        log_info(f"You may need to run manually: sudo tee {path}")
        return False
    # The rule exists and works; failing to record ownership is not a failed
    # rule. Unmanaged uninstall reads this receipt too, so record it regardless
    # of whether a managed generation is active.
    try:
        try:
            from ..managed_install import record_ownership, digest
        except ImportError:
            from managed_install import record_ownership, digest
        if not record_ownership('permission', {'kind': 'rule', 'path': str(path),
                                               'added': True, 'sha256': digest(path)}):
            raise record_ownership.last_error
    except (OSError, ValueError, TypeError, ImportError) as exc:
        log_warning(f'Created the udev rule but could not record ownership: {exc}')
    return True


def setup_permissions(need_input_group: bool = True, *, issues=None) -> bool:
    """Set up device permissions (requires sudo).

    need_input_group: the hotkey is read from the keyboard devices through
    evdev, which only the input group can open. A compositor binding needs
    neither that nor a logout.

    Returns True when a new group membership still needs a fresh login.
    Optional issues collects actions for the setup completion summary.
    """
    log_info("Setting up permissions...")

    # Safer way to get username
    username = os.environ.get('SUDO_USER') or os.environ.get('USER') or getpass.getuser()
    if not username:
        log_error("Could not determine username for permissions setup.")
        if issues is not None:
            issues.append('Set USER to your login name, then rerun: hyprwhspr setup')
        return False

    any_failures = False
    relogin_needed = False

    if not need_input_group:
        log_info("Shortcut comes from your compositor; no group changes needed")
    else:
        try:
            # Establish prior membership for every install flavour, so uninstall
            # can tell a membership we added from one the user already had.
            member, active = _input_group_state(username)
            if member:
                log_info("Already in the input group")
                relogin_needed = active is False
            else:
                result = run_sudo_command(['usermod', '-a', '-G', 'input', username], check=False)
                if result.returncode == 0:
                    if member is not None:
                        # Both uninstallers drive group removal purely from this receipt.
                        try:
                            try:
                                from ..managed_install import record_ownership
                            except ImportError:
                                from managed_install import record_ownership
                            record_ownership('permission', {'kind': 'group', 'user': username,
                                                            'group': 'input', 'added': True})
                        except ImportError as exc:
                            log_warning(f'Group added, but ownership could not be recorded: {exc}')
                    log_success("Added user to the input group")
                    relogin_needed = active is not True
                else:
                    log_warning(f"Failed to add user to the input group (exit code {result.returncode})")
                    log_info("You may need to run manually: sudo usermod -a -G input $USER")
                    any_failures = True
        except Exception as e:
            log_warning(f"Failed to add user to the input group: {e}")
            any_failures = True

    # Load uinput module
    if not Path('/dev/uinput').exists():
        log_info("Loading uinput module...")
        try:
            result = run_sudo_command(['modprobe', 'uinput'], check=False)
            if result.returncode != 0:
                log_warning("Failed to load uinput module")
                any_failures = True
        except Exception as e:
            log_warning(f"Failed to load uinput module: {e}")
            any_failures = True
        import time
        time.sleep(2)

    # Two rules. The uaccess rule gives the active session /dev/uinput at once,
    # so the private ydotoold types with no group and no logout. The group rule
    # is the fallback where logind does not see an active session. The input
    # group itself is for the evdev hotkey, which reads /dev/input/event*.
    udev_rule_created = False
    for udev_rule, rule_content in ((UACCESS_RULE_PATH, UACCESS_RULE_CONTENT),
                                    (_select_uinput_rule(), UINPUT_RULE_CONTENT)):
        if udev_rule.exists():
            continue
        log_info(f"Creating udev rule {udev_rule.name}...")
        try:
            if _write_udev_rule(udev_rule, rule_content):
                log_success("udev rule created")
                udev_rule_created = True
            else:
                any_failures = True
        except Exception as e:
            log_warning(f"Failed to create udev rule: {e}")
            any_failures = True
    if not udev_rule_created:
        log_info("udev rules already exist")

    # Reload udev when this run changed the rules, or when /dev/uinput is still
    # not writable. udev only applies GROUP=/MODE=/uaccess on a device event, so
    # a rule left by an earlier failed run — or written by hand, as the hint
    # above asks — does nothing for the already-present node until it is
    # re-triggered. This is the documented repair path ("re-run hyprwhspr
    # setup"), so it must not be skipped just because the rule file exists.
    uinput_device = Path('/dev/uinput')
    if udev_rule_created or (uinput_device.exists() and not os.access(uinput_device, os.W_OK)):
        try:
            result1 = run_sudo_command(['udevadm', 'control', '--reload-rules'], check=False)
            result2 = run_sudo_command(['udevadm', 'trigger', '--name-match=uinput'], check=False)
            if (result1.returncode == 0 and result2.returncode == 0) or os.access(uinput_device, os.W_OK):
                # `udevadm trigger` can report EINVAL on otherwise correctly
                # configured systems; a writable device means it did its job.
                log_success("udev rules reloaded")
            else:
                log_warning("Failed to reload udev rules")
                log_info("You may need to run manually: sudo udevadm control --reload-rules && sudo udevadm trigger")
                any_failures = True
        except Exception as e:
            log_warning(f"Failed to reload udev rules: {e}")
            any_failures = True
    else:
        log_info("udev rules already applied")

    if any_failures:
        log_warning("Some permission setup commands failed. You may need to run them manually as root.")
        if issues is not None:
            issues.append('Resolve the permission errors above, then rerun: hyprwhspr setup')
    if relogin_needed:
        log_warning("Log out and back in so the input group applies; the shortcut needs it")
    return relogin_needed
