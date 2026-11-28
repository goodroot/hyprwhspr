"""
Install commands for hyprwhspr — omarchy automated install and its helpers
"""

import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

from .onnx import resolve_model, prepare_selection, apply_selection, orukeet_needs_onnx

try:
    from ..config_manager import ConfigManager
except ImportError:
    from config_manager import ConfigManager

try:
    from ..installation import tray_command as stable_tray_command
except ImportError:
    from installation import tray_command as stable_tray_command

try:
    from ..paths import CONFIG_FILE
except ImportError:
    from paths import CONFIG_FILE

try:
    from ..backend_utils import BACKEND_IMPORT_MODULES, LOCAL_INSTALL_BACKENDS, normalize_backend
except ImportError:
    from backend_utils import BACKEND_IMPORT_MODULES, LOCAL_INSTALL_BACKENDS, normalize_backend

try:
    from ..backend_installer import VENV_DIR, PYWHISPERCPP_MODELS_DIR, check_model_validity
except ImportError:
    from backend_installer import VENV_DIR, PYWHISPERCPP_MODELS_DIR, check_model_validity

try:
    from ..output_control import (
        log_info, log_success, log_warning, log_error, run_command
    )
except ImportError:
    from output_control import (
        log_info, log_success, log_warning, log_error, run_command
    )

from ._shared import (HYPRWHSPR_ROOT, USER_HOME, _check_mise_active,
                      _create_mise_free_environment)
from .maintenance import validate_command
from .noctalia import _noctalia_detected, noctalia_command
from .systemd import (systemd_command, systemd_restart,
                      _is_service_running_via_systemd)
from .waybar import waybar_command



# ==================== Install Commands ====================

def _prepare_qwen_model(backend: str, explicit_model: str | None) -> bool:
    """Validate and persist an explicit Qwen model before its payload install."""
    if backend != 'qwen3-asr' or not explicit_model:
        return True
    try:
        from ..qwen3_asr_runtime import QWEN3_ASR_MODELS
    except ImportError:
        from qwen3_asr_runtime import QWEN3_ASR_MODELS
    if explicit_model not in QWEN3_ASR_MODELS:
        choices = ', '.join(QWEN3_ASR_MODELS)
        log_error(f"Unknown Qwen3-ASR model '{explicit_model}'. Available models: {choices}")
        return False
    config = ConfigManager()
    config.set_setting('qwen3_asr_model', explicit_model)
    if not config.save_config():
        log_error('Could not save the Qwen3-ASR model selection before installation')
        return False
    return True

def _auto_download_model(model: str = 'base') -> bool:
    """Download a Whisper model without prompts; True once it is verified in place."""
    from backend_installer import download_pywhispercpp_model

    return download_pywhispercpp_model(model)


def _hypr_config_dir() -> Path:
    return Path(os.environ.get('XDG_CONFIG_HOME', USER_HOME / '.config')) / 'hypr'


def _hyprland_uses_lua() -> bool:
    # Hyprland loads hyprland.lua instead of any .conf file.
    return (_hypr_config_dir() / 'hyprland.lua').exists()


def _edit_hyprland_bindings() -> bool:
    """
    Set up Hyprland compositor bindings in config file.
    
    Returns:
        True if bindings were added successfully, False otherwise
    """
    hypr_config_dir = _hypr_config_dir()
    tray_command = stable_tray_command(HYPRWHSPR_ROOT)
    if tray_command is None:
        return False
    if _hyprland_uses_lua():
        # An appended bindd would never load. Text matches cannot establish that Lua
        # code runs or registers a binding, so always show the manual step.
        lua_command = f'{tray_command} record'.replace('\\', '\\\\').replace('"', '\\"')
        log_warning(f"Lua config detected: {hypr_config_dir / 'hyprland.lua'}")
        log_warning("The shortcut stays off until this line is in your Lua config (skip if already there), then: hyprctl reload")
        print(f'  hl.bind("SUPER + ALT + D", hl.dsp.exec_cmd("{lua_command}"), {{ description = "Speech-to-text" }})')
        return False
    if os.environ.get('HYPRWHSPR_GENERATION'):
        from managed_install import Installation
        from managed_integrations import stable_hyprland_content
        data = Installation().data
    bindings_file = hypr_config_dir / 'bindings.conf'
    hyprland_conf = hypr_config_dir / 'hyprland.conf'
    
    # Determine which file to use
    target_file = None
    if bindings_file.exists():
        target_file = bindings_file
        log_info(f"Found bindings file: {bindings_file}")
    elif hyprland_conf.exists():
        target_file = hyprland_conf
        log_info(f"Found hyprland.conf, using it instead: {hyprland_conf}")
    else:
        # Create bindings.conf if neither exists
        target_file = bindings_file
        try:
            hypr_config_dir.mkdir(parents=True, exist_ok=True)
            log_info(f"Creating bindings file: {bindings_file}")
        except Exception as e:
            log_warning(f"Could not create Hyprland config directory: {e}")
            log_warning("Skipping Hyprland bindings setup - see README for manual setup")
            return False
    
    if target_file:
        # Check if bindings already exist
        bindings_exist = False
        try:
            if target_file.exists():
                with open(target_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                    if os.environ.get('HYPRWHSPR_GENERATION'):
                        updated = stable_hyprland_content(content, data, [HYPRWHSPR_ROOT, data / 'src'])
                        if updated != content:
                            from managed_install import atomic_text
                            atomic_text(target_file.resolve(), updated, target_file.stat().st_mode & 0o777)
                            content = updated
                            log_success('Updated Hyprland binding to the stable managed launcher')
                            if shutil.which('hyprctl') and os.environ.get('HYPRLAND_INSTANCE_SIGNATURE'):
                                run_command(['hyprctl', 'reload'], check=False)
                    expected = shlex.split(tray_command) + ['record']
                    stale = False
                    for line in content.splitlines():
                        if line.lstrip().startswith('#'):
                            continue
                        match = re.search(r'\bexec,\s*(.*)$', line)
                        if not match:
                            continue
                        try:
                            command = shlex.split(match.group(1))
                        except ValueError:
                            continue
                        if command == expected:
                            bindings_exist = True
                        elif command and command[-1] == 'record' and (
                                'hyprwhspr-tray' in match.group(1) or '--managed-tray' in match.group(1)):
                            # Only a competing *record* binding conflicts. Other tray
                            # actions (restart, status) legitimately coexist.
                            stale = True
                    if stale:
                        # Warn even when an owned binding also exists: the foreign one still
                        # fires and may invoke a tray script that is already gone.
                        log_warning(f'Existing dictation binding in {target_file} targets another installation. Replace its exec command with: {tray_command} record')
                        if not bindings_exist:
                            return False
        except (OSError, UnicodeError) as e:
            log_warning(f'Could not safely read or update {target_file}: {e}; file preserved')
            return False

        if bindings_exist:
            log_info("Hyprland bindings already exist, skipping")
            return True
        else:
            # Append bindings to file
            try:
                with open(target_file, 'a', encoding='utf-8') as f:
                    f.write('\n# hyprwhspr - Toggle mode (added by hyprwhspr setup)\n')
                    f.write('# Press once to start, press again to stop\n')
                    f.write(f'bindd = SUPER ALT, D, Speech-to-text, exec, {tray_command} record\n')
                log_success(f"Added Hyprland bindings to {target_file}")
                if shutil.which('hyprctl') and os.environ.get('HYPRLAND_INSTANCE_SIGNATURE'):
                    run_command(['hyprctl', 'reload'], check=False)
                    log_success("Reloaded Hyprland config to apply bindings")
                else:
                    log_info("Restart Hyprland or reload config to apply bindings")
                return True
            except PermissionError:
                log_warning(f"Permission denied writing to {target_file}")
                log_warning("Could not add bindings automatically - see README for manual setup")
                return False
            except Exception as e:
                log_warning(f"Could not write to {target_file}: {e}")
                log_warning("Could not add bindings automatically - see README for manual setup")
                return False
    
    return False


def _verify_installation_step(step_name: str, verify_func) -> bool:
    """
    Generic helper to verify an installation step.
    
    Args:
        step_name: Human-readable name of the step
        verify_func: Function that returns True if verification passes, False otherwise
        
    Returns:
        True if verification passes, False otherwise
    """
    try:
        if verify_func():
            log_success(f"✓ {step_name} verified")
            return True
        else:
            log_error(f"✗ {step_name} verification failed")
            return False
    except Exception as e:
        log_error(f"✗ {step_name} verification error: {e}")
        return False


def _verify_backend_installation(backend: str) -> bool:
    """
    Verify that backend is actually importable from venv.

    Args:
        backend: Backend name (e.g., 'nvidia', 'vulkan', 'cpu', 'onnx-asr')

    Returns:
        True if backend is importable, False otherwise
    """
    if backend not in LOCAL_INSTALL_BACKENDS:
        # For non-local backends, skip import check
        return True

    if backend == 'parakeet-cpp':
        try:
            from ..parakeet_cpp_runtime import is_installed
        except ImportError:
            from parakeet_cpp_runtime import is_installed
        return is_installed(config=ConfigManager())

    if backend == 'qwen3-asr':
        # Inference lives in the llama.cpp sidecar, so there is no import to
        # check; is_installed() is the same resolver the backend launches with,
        # so verification cannot pass against a runtime that will never be used.
        try:
            from ..qwen3_asr_runtime import is_installed
        except ImportError:
            from qwen3_asr_runtime import is_installed
        return is_installed(config=ConfigManager())

    venv_python = VENV_DIR / 'bin' / 'python'
    if not venv_python.exists():
        return False

    import_module = BACKEND_IMPORT_MODULES[backend]

    try:
        result = subprocess.run(
            [str(venv_python), '-c', f'import {import_module}'],
            check=False,
            capture_output=True,
            text=True,
            timeout=10
        )
        return result.returncode == 0
    except Exception:
        return False


def _verify_config_created() -> bool:
    """
    Verify that config file exists and contains expected settings.
    
    Returns:
        True if config is valid, False otherwise
    """
    config_file = CONFIG_FILE
    if not config_file.exists():
        return False
    
    try:
        config = ConfigManager()
        # Check that essential settings exist
        backend = config.get_setting('transcription_backend')
        recording_mode = config.get_setting('recording_mode')
        return backend is not None and recording_mode is not None
    except Exception:
        return False


def _verify_service_running() -> bool:
    """
    Verify that systemd service is actually running.
    
    Returns:
        True if service is active, False otherwise
    """
    return _is_service_running_via_systemd()


def _verify_model_downloaded(model_name: str = 'base') -> bool:
    """True when the model passes the same integrity check the service runs."""
    return check_model_validity(PYWHISPERCPP_MODELS_DIR / f'ggml-{model_name}.bin')


def _shortcut_label(config, bound_here: bool) -> str:
    if bound_here:
        return 'Super+Alt+D'
    if config.get_setting('external_bindings', False):
        return 'your dictation shortcut'
    return config.get_setting('primary_shortcut') or 'Super+Alt+D'


def _shortcut_lacks_keyboard_access(config) -> bool:
    """The evdev hotkey needs the input group active in this session."""
    if config.get_setting('external_bindings', False):
        return False
    import grp
    try:
        gid = grp.getgrnam('input').gr_gid
    except KeyError:
        return False
    return gid not in os.getgroups() and gid != os.getegid()


def omarchy_command(args=None):
    """
    Automated setup

    This command:
    1. Auto-detects GPU hardware (NVIDIA/AMD/Intel/CPU) or uses specified backend
    2. Installs Whisper to match: faster-whisper on NVIDIA or CPU, whisper.cpp
       with Vulkan on AMD/Intel
    3. Configures defaults (auto recording mode unless you chose another,
       bar integration for detected shells); other existing settings are kept
    4. Sets up and starts systemd service
    5. Validates installation

    All without user interaction.

    Args:
        args: Optional argparse namespace with:
            - backend: 'faster-whisper', 'nvidia', 'vulkan', 'cpu', 'onnx-asr',
              'parakeet-cpp' or 'qwen3-asr' (default: auto-detect)
            - model: Model name to download (default: 'large-v3-turbo' for
              faster-whisper on NVIDIA, else 'base' for whisper, auto for onnx-asr)
            - no_waybar: Skip bar integration (Waybar/Noctalia)
            - no_mic_osd: Disable mic-osd visualization
            - no_systemd: Skip systemd service setup
            - hypr_bindings: Enable compositor bindings (Hyprland, niri, Sway, GNOME)
            - python_path: Path to Python executable for venv creation

    Note: Hyprland compositor bindings are NOT configured by default.
    Use 'hyprwhspr setup' for interactive setup with Hyprland compositor options,
    or use --hypr-bindings flag.
    """
    # Import functions we need
    from backend_installer import detect_gpu_type, install_backend
    from config_manager import ConfigManager

    # Extract CLI options with defaults for backwards compatibility
    explicit_backend = getattr(args, 'backend', None) if args else None
    explicit_model = getattr(args, 'model', None) if args else None
    skip_waybar = getattr(args, 'no_waybar', False) if args else False
    skip_mic_osd = getattr(args, 'no_mic_osd', False) if args else False
    skip_systemd = getattr(args, 'no_systemd', False) if args else False
    enable_hypr_bindings = getattr(args, 'hypr_bindings', False) if args else False
    python_path = getattr(args, 'python_path', None) if args else None

    # 1. Print banner
    print("\n" + "="*60)
    print("hyprwhspr - automated setup")
    print("="*60)

    # 2. Check and handle MISE
    mise_active, mise_details = _check_mise_active()
    mise_free_env = None
    if mise_active:
        log_warning("MISE detected - using explicit interpreter paths without changing manager configuration")
        log_warning(f"Details:\n    {mise_details}")
        mise_free_env = _create_mise_free_environment()
        # Note: install_backend() already handles MISE warnings

    # 3. Determine backend (explicit or auto-detect). Matches the interactive
    # Whisper entry: faster-whisper covers NVIDIA and CPU; whisper.cpp only
    # earns its place on AMD/Intel through Vulkan.
    gpu_type = None
    if explicit_backend:
        backend = explicit_backend
        log_info(f"Using specified backend: {backend.upper()}")
    else:
        log_info("Detecting hardware...")
        gpu_type = detect_gpu_type()  # Returns 'nvidia', 'vulkan', or 'cpu'
        backend = 'vulkan' if gpu_type == 'vulkan' else 'faster-whisper'

        gpu_descriptions = {
            'nvidia': 'NVIDIA GPU with CUDA acceleration',
            'vulkan': 'GPU with Vulkan acceleration (AMD/Intel/other)',
            'cpu': 'CPU-only (no GPU detected)'
        }

        log_success(f"Detected: {gpu_descriptions[gpu_type]}")

    log_info(f"Installing: {backend.upper()} backend")

    # The payload installer reads this setting to choose the GGUF pair. Resolve
    # it before installation so setup cannot download one model and configure
    # another afterward.
    if backend == 'parakeet-cpp' and explicit_model:
        try:
            from ..parakeet_cpp_runtime import MODEL_ID
        except ImportError:
            from parakeet_cpp_runtime import MODEL_ID
        if explicit_model != MODEL_ID:
            log_error(f'Parakeet.cpp supports only {MODEL_ID}')
            return False
    if not _prepare_qwen_model(backend, explicit_model):
        return False
    if orukeet_needs_onnx(explicit_model, backend):
        return False

    onnx_selection = None
    if backend == 'onnx-asr':
        settings = ConfigManager().get_all_settings()
        onnx_selection = resolve_model(settings, explicit_model)
        unchanged = normalize_backend(settings.get('transcription_backend')) == 'onnx-asr'
        current = resolve_model(settings) if unchanged else None

    # 4. Install backend
    print("\n" + "="*60)
    print("Backend Installation")
    print("="*60)

    if not install_backend(backend, force_rebuild=False, custom_python=python_path):
        log_error("Backend installation failed")
        return False
    
    # 4.5. Verify backend installation
    print("\n" + "="*60)
    print("Verifying Backend Installation")
    print("="*60)
    if not _verify_installation_step("Backend installation", lambda: _verify_backend_installation(backend)):
        log_error("Backend installation verification failed - installation may be incomplete")
        return False

    if onnx_selection:
        onnx_selection = prepare_selection(onnx_selection, current)

    # 5. Configure defaults
    log_info("Configuring defaults...")
    config = ConfigManager()
    # Config is saved sparse, so a default value means the user never chose one.
    if config.get_setting('recording_mode') == config.default_config.get('recording_mode'):
        config.set_setting('recording_mode', 'auto')

    # Configure backend-specific settings
    if backend == 'onnx-asr':
        apply_selection(config, onnx_selection)
        log_info(f"Configured onnx-asr with model: {onnx_selection[0]}")
    elif backend == 'parakeet-cpp':
        config.set_setting('transcription_backend', 'parakeet-cpp')
    elif backend == 'faster-whisper':
        if explicit_model:
            fw_model = explicit_model
        else:
            # Explicit --backend faster-whisper did not detect; ask the installer.
            if gpu_type is None:
                gpu_type = detect_gpu_type()
            fw_model = 'large-v3-turbo' if gpu_type == 'nvidia' else 'base'
        config.set_setting('transcription_backend', 'faster-whisper')
        config.set_setting('faster_whisper_model', fw_model)
        log_info(f"Configured faster-whisper with model: {fw_model}")
    elif backend == 'qwen3-asr':
        try:
            from ..qwen3_asr_runtime import DEFAULT_MODEL
        except ImportError:
            from qwen3_asr_runtime import DEFAULT_MODEL
        config.set_setting('transcription_backend', 'qwen3-asr')
        qwen_model = explicit_model or DEFAULT_MODEL
        config.set_setting('qwen3_asr_model', qwen_model)
        log_info(f"Configured qwen3-asr with model: {qwen_model}")
    else:
        config.set_setting('transcription_backend', 'pywhispercpp')
        # Set whisper model (defaults to 'base')
        whisper_model = explicit_model or 'base'
        config.set_setting('model', whisper_model)
        log_info(f"Configured pywhispercpp with model: {whisper_model}")

    # Configure mic-osd (enabled by default; --no-mic-osd disables it)
    if skip_mic_osd:
        config.set_setting('mic_osd_enabled', False)

    # Configure compositor bindings if requested. Hyprland keeps its historical
    # behaviour (the flag alone enables them); elsewhere the binding must land.
    bound_here = False
    if enable_hypr_bindings:
        from .bindings import detect_compositor, setup_compositor_binding
        compositor = None if os.environ.get('HYPRLAND_INSTANCE_SIGNATURE') else detect_compositor()
        if compositor is None or setup_compositor_binding(compositor):
            config.set_setting('external_bindings', True)
            config.set_setting('grab_keys', False)
            bound_here = True
            log_info("Compositor bindings enabled")

    if not config.save_config():
        log_error('Could not save configuration; retry setup. Downloaded files are retained.')
        return False
    log_success("Configuration saved")
    
    # 5.5. Verify config creation
    if not _verify_installation_step("Config creation", _verify_config_created):
        log_error("Config verification failed - configuration may be incomplete")
        return False

    # Each entry is (what is wrong, the command that fixes it).
    remaining = []

    # 6. Download model (for local whisper backends only)
    # onnx-asr models download automatically on first use
    model_ready = True
    if backend in ['cpu', 'nvidia', 'vulkan']:
        model_to_download = explicit_model or 'base'
        model_ready = (_auto_download_model(model_to_download) and _verify_installation_step(
            "Model download", lambda: _verify_model_downloaded(model_to_download)))
        if not model_ready:
            remaining.append((f"Model {model_to_download} is not ready",
                              f"hyprwhspr model download {model_to_download}"))
    elif backend == 'faster-whisper':
        from .models import download_faster_whisper_model
        model_ready = download_faster_whisper_model(fw_model)
        if not model_ready:
            remaining.append((f"Model {fw_model} is not ready",
                              f"hyprwhspr model download {fw_model}"))
    elif backend == 'onnx-asr':
        log_info("onnx-asr model downloaded during setup")
    elif backend == 'qwen3-asr':
        log_info("Qwen3-ASR runtime and model downloaded during setup")

    # 7. Bar integration (whichever supported shells are detected, unless skipped)
    print("\n" + "="*60)
    print("Bar Integration")
    print("="*60)

    if skip_waybar:
        log_info("Bar integration skipped (--no-waybar)")
    else:
        waybar_config = Path.home() / '.config' / 'waybar' / 'config.jsonc'
        if waybar_config.exists():
            log_info("Waybar detected - installing integration...")
            waybar_command('install')
        else:
            log_info("Waybar not detected - skipping")
        if _noctalia_detected():
            log_info("Noctalia detected - installing integration...")
            noctalia_command('install')
        else:
            log_info("Noctalia not detected - skipping")

    # 8. Systemd service (unless skipped). A service started without its model
    # would only fail to load, so it waits for the repair.
    print("\n" + "="*60)
    print("Systemd Service")
    print("="*60)

    start_service = not skip_systemd and model_ready
    if skip_systemd:
        log_info("Systemd service setup skipped (--no-systemd)")
    elif not model_ready:
        log_warning("Service not started: the model is not ready")
        remaining.append(("Service not started", "hyprwhspr systemd install"))
    else:
        service_ok = systemd_command('install') is not False

        try:
            # Use MISE-free environment if MISE was detected
            env = mise_free_env if mise_free_env else None
            run_command(['systemctl', '--user', 'enable', 'hyprwhspr.service'], check=True, env=env)
            run_command(['systemctl', '--user', 'start', 'hyprwhspr.service'], check=True, env=env)
            log_success("Service enabled and started")
        except Exception as e:
            service_ok = False
            log_warning(f"Could not start service: {e}")

        # 8.5. Verify service is running
        print("\n" + "="*60)
        print("Verifying Service Status")
        print("="*60)
        if not _verify_installation_step("Service running", _verify_service_running):
            service_ok = False
            log_warning("Service verification failed - service may not be running")
        if not service_ok:
            start_service = False
            remaining.append(("Service is not running", "hyprwhspr systemd install"))

    # 9. Validate
    print("\n" + "="*60)
    print("Validation")
    print("="*60)
    if validate_command() is False:
        remaining.append(("Validation found problems", "hyprwhspr validate"))

    # 10. Restart service for clean initialization (only if it started)
    if start_service:
        print("\n" + "="*60)
        print("Service Restart")
        print("="*60)
        log_info("Restarting service to ensure clean initialization...")
        if systemd_restart() is False:
            remaining.append(("Service restart failed", "systemctl --user restart hyprwhspr"))
        else:
            log_success("Service restarted with clean state")

    # 11. Completion
    print("\n" + "="*60)
    if remaining:
        print("Setup finished with steps remaining")
        print("="*60)
        print("\nInstalled work is kept. To finish, run:")
        for problem, command in remaining:
            print(f"  {problem}: {command}")
        print("\nThen check with: hyprwhspr validate")
        return False

    shortcut = _shortcut_label(config, bound_here)
    print("Setup Complete!")
    print("="*60)
    if skip_systemd:
        print("\nInstallation complete. The service was not set up (--no-systemd).")
        print("\nNext steps:")
        print("  1. Start the service: hyprwhspr systemd install")
        print(f"  2. Then press {shortcut} to start dictating")
    else:
        print("\nInstallation complete. The service is ready.")
        print("\nNext steps:")
        print(f"  1. Press {shortcut} to start dictating")
    if config.get_setting('recording_mode') == 'auto':
        print("  Tap (<400ms) to toggle, hold (>=400ms) for push-to-talk")
    else:
        print(f"  Recording mode kept as '{config.get_setting('recording_mode')}'")
    if _shortcut_lacks_keyboard_access(config):
        print("\nThe shortcut cannot read your keyboard yet. Run: hyprwhspr setup")
        print("Or bind 'hyprwhspr record toggle' in your compositor.")
    print("\nFor help: hyprwhspr --help")

    return True


def _setup_hyprland_bindings() -> bool:
    if not os.environ.get('HYPRWHSPR_GENERATION'):
        return _edit_hyprland_bindings()
    from managed_integrations import edit_files
    base = _hypr_config_dir()
    paths = [base / 'bindings.conf', base / 'hyprland.conf']
    with edit_files(paths, paths) as proceed:
        return _edit_hyprland_bindings() if proceed else False
