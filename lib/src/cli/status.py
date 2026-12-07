"""
Overall status command for hyprwhspr
"""

import os
import json
import getpass
import subprocess
from pathlib import Path

try:
    from .. import paths
except ImportError:
    import paths

try:
    from ..config_manager import ConfigManager
except ImportError:
    from config_manager import ConfigManager

try:
    from ..backend_utils import normalize_backend
except ImportError:
    from backend_utils import normalize_backend

try:
    from ..backend_installer import get_install_state, STATE_FILE
except ImportError:
    from backend_installer import get_install_state, STATE_FILE

try:
    from ..output_control import (log_info, log_success, log_warning, log_error,
                                  run_command)
except ImportError:
    from output_control import (log_info, log_success, log_warning, log_error,
                                run_command)

try:
    from ..installation import is_nix_install, nix_summary
except ImportError:
    from installation import is_nix_install, nix_summary

from ._shared import SERVICE_NAME
from .models import (model_status, onnx_asr_model_status,
                     faster_whisper_model_status, cohere_transcribe_model_status,
                     qwen3_asr_model_status, parakeet_cpp_model_status)
from .waybar import waybar_status
from .noctalia import (_noctalia_detected, _noctalia_integration_installed,
                       noctalia_status)


# ==================== Status Command ====================

def status_command():
    """Overall status check"""
    log_info("Checking hyprwhspr status...")

    print("\n[Installation]")
    state, error = ('nix', None) if is_nix_install() else get_install_state()
    if state == 'nix':
        log_success(f'Installation: {nix_summary()}')
    elif state == 'completed':
        log_success("Installation state: completed")
    elif state == 'failed':
        log_error("Installation state: failed")
    else:
        log_warning(f"Installation state: {state}")
    if error:
        print("Last installation error:")
        error_lines = error.splitlines()
        print('\n'.join(error_lines[:20]))
        if len(error_lines) > 20:
            print(f"… diagnostic truncated; full details: {STATE_FILE}")
    
    # Check systemd service
    print("\n[Systemd Service]")
    try:
        result = run_command(
            ['systemctl', '--user', 'is-active', SERVICE_NAME],
            check=False,
            capture_output=True
        )
        if result.returncode == 0:
            log_success(f"Service is active")
        else:
            log_warning(f"Service is not active")
    except subprocess.CalledProcessError as e:
        log_error(f"Failed to check service: {e}")
    
    # Check waybar config
    print("\n[Waybar Integration]")
    waybar_status()

    # Check Noctalia integration (only meaningful when the shell is present,
    # and only in detail once the integration has actually been installed)
    print("\n[Noctalia Integration]")
    if not _noctalia_detected():
        log_info("Noctalia not detected - skipping")
    elif not _noctalia_integration_installed():
        log_info("Noctalia detected, integration not installed (run: hyprwhspr noctalia install)")
    else:
        noctalia_status()
    
    # Check user config
    print("\n[User Config]")
    config_file = paths.CONFIG_FILE
    if config_file.exists():
        log_success(f"Config exists: {config_file}")
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                json.load(f)
        except json.JSONDecodeError as e:
            log_warning(f"Config file is invalid, hyprwhspr will be using default config. Please check config line {e.lineno}, column  {e.colno}.")
    else:
        log_warning("Config file not found")
    
    # Check models (backend-aware: pywhispercpp vs faster-whisper vs Parakeet/onnx-asr)
    print("\n[Models]")
    try:
        config = ConfigManager()
        backend = normalize_backend(config.get_setting('transcription_backend', 'pywhispercpp'))
        if backend == 'faster-whisper':
            faster_whisper_model_status()
        elif backend == 'onnx-asr':
            onnx_asr_model_status()
        elif backend == 'cohere-transcribe':
            cohere_transcribe_model_status(config)
        elif backend == 'parakeet-cpp':
            parakeet_cpp_model_status(config)
        elif backend == 'qwen3-asr':
            qwen3_asr_model_status(config)
        else:
            model_status()
    except Exception:
        model_status()
    
    # Check permissions
    print("\n[Permissions]")
    check_permissions()


def _external_bindings_enabled() -> bool:
    try:
        return bool(ConfigManager().get_setting('external_bindings', False))
    except Exception:
        return False


def check_permissions():
    """Check user permissions"""
    import grp
    
    # Get username safely
    username = os.environ.get('SUDO_USER') or os.environ.get('USER') or getpass.getuser()
    if not username:
        log_error("Could not determine username for permissions check")
        return
    
    # Check groups
    user_groups = [g.gr_name for g in grp.getgrall() if username in g.gr_mem]
    user_groups.append(grp.getgrgid(os.getgid()).gr_name)
    
    # Only the evdev hotkey reads keyboard devices; a compositor binding needs no group.
    if _external_bindings_enabled():
        log_success("Shortcut comes from your compositor; no group needed")
    elif 'input' in user_groups:
        log_success("User in 'input' group")
    else:
        log_warning("User NOT in 'input' group; the shortcut cannot read the keyboard")
    
    # Check uinput
    uinput_path = Path('/dev/uinput')
    if uinput_path.exists():
        if os.access(uinput_path, os.R_OK | os.W_OK):
            log_success("/dev/uinput is accessible")
        else:
            log_warning("/dev/uinput exists but is not accessible")
    else:
        log_warning("/dev/uinput does not exist")
