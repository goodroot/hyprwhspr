"""
Configuration management commands for hyprwhspr
"""

import os
import re
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from rich.prompt import Prompt, Confirm

try:
    from ..config_manager import ConfigManager, build_default_config, normalize_legacy_config
except ImportError:
    from config_manager import ConfigManager, build_default_config, normalize_legacy_config

try:
    from ..output_control import log_info, log_success, log_warning, log_error
except ImportError:
    from output_control import log_info, log_success, log_warning, log_error

from ._shared import (USER_CONFIG_DIR, _accessibility_bridge_enabled,
                      _is_gnome_or_mutter_session, _is_kde_plasma_session,
                      _is_x11_session)


# ==================== Config Commands ====================

def config_command(action: str, show_all: bool = False, key: Optional[str] = None,
                   value: Optional[str] = None):
    """Handle config subcommands. Returns False when the command failed."""
    if action == 'get':
        return get_config_value(key)
    if action == 'set':
        return set_config_value(key, value)
    if action == 'init':
        setup_config()
    elif action == 'show':
        show_config(show_all=show_all)
    elif action == 'edit':
        edit_config()
    elif action == 'secondary-shortcut':
        configure_secondary_shortcut()
    elif action == 'focused-window':
        show_focused_window_config_identifiers()
    else:
        log_error(f"Unknown config action: {action}")


def _explain_undetected_window(sway_reason=None):
    """Explain why the focused window could not be identified, and what to do.

    GNOME and KDE run native-Wayland windows that no compositor IPC of ours can
    query, so detection there depends on the AT-SPI accessibility bridge. Saying
    only "not detected" sends people hunting for a fault on their machine.
    """
    print("  not detected")

    # On X11 the focused window comes from xdotool, not AT-SPI, so pointing at
    # the accessibility bridge there would send people down the wrong path.
    if _is_x11_session():
        if not shutil.which('xdotool') or not shutil.which('xprop'):
            print("\nX11 windows are identified with `xdotool` and `xprop`, which are")
            print("not both installed. Install them and run this command again.")
        print("\nPaste falls back to Ctrl+V — wrong in terminals. Set `paste_mode`")
        print('to choose one shortcut for every app:  "paste_mode": "ctrl_shift"')
        return

    if sway_reason is not None:
        from sway_focus import IPC_UNAVAILABLE, MULTI_SEAT, REASON_TEXT
        print(f"\n{REASON_TEXT[sway_reason]}. Nothing will paste.")
        print({
            IPC_UNAVAILABLE: "Check SWAYSOCK, then restart hyprwhspr. See docs/usage/PASTE.md.",
            MULTI_SEAT: "Sway paste needs exactly one seat. See docs/usage/PASTE.md.",
        }.get(sway_reason, "Focus a window and retry."))
        return

    on_gnome = _is_gnome_or_mutter_session()
    on_kde = _is_kde_plasma_session()

    if on_gnome or on_kde:
        desktop = "GNOME" if on_gnome else "KDE Plasma"
        bridge = _accessibility_bridge_enabled()
        print(f"\n{desktop} windows are identified through the AT-SPI accessibility")
        print("bridge; hyprwhspr has no other way to see them.")
        if bridge is False:
            print("\nThe bridge is currently OFF. Enable it with:")
        elif bridge is None:
            print("\nAccessibility bridge state: unknown. Enable it with:")
        else:
            print("\nThe bridge reports ON, but this window still isn't visible —")
            print("apps started before it was enabled need a restart. Re-enable with:")
        if on_gnome:
            print("  gsettings set org.gnome.desktop.interface toolkit-accessibility true")
        else:
            print("  busctl --user set-property org.a11y.Bus /org/a11y/bus \\")
            print("      org.a11y.Status IsEnabled b true")
        print("\nThen restart the app you want detected and run this command again.")
        print("(`hyprwhspr setup` offers this too.)")

    print("\nUntil a window is detected, paste falls back to Ctrl+V — wrong in")
    print("terminals. Set `paste_mode` to choose one shortcut for every app:")
    print('  "paste_mode": "ctrl_shift"')
    print("Per-app `applications` rules need an identifier, so they cannot help")
    print("while detection is unavailable.")


def show_focused_window_config_identifiers():
    """Print identifiers that can be used in the applications config object."""
    try:
        from text_injector import TextInjector

        injector = TextInjector(config_manager=ConfigManager(verbose=False))
        sway_reason = None
        try:
            if injector._sway is not None:
                window_info, sway_reason = injector._sway.lookup()
            else:
                window_info = injector._get_active_window_info()
            identifiers = TextInjector.focused_window_identifiers(window_info)
        finally:
            injector.close()

        print("\nFocused window:")
        if not window_info:
            _explain_undetected_window(sway_reason)
            return

        for key in ('source', 'class', 'app_id', 'title'):
            value = window_info.get(key)
            if value:
                print(f"  {key}: {value}")

        print("\nConfig identifiers:")
        if identifiers:
            for identifier in identifiers:
                print(f"  {identifier}")
        else:
            print("  none")
    except Exception as e:
        log_error(f"Failed to inspect focused window: {e}")


def setup_config(backend: Optional[str] = None, model: Optional[str] = None, remote_config: Optional[dict] = None):
    """Create or update user config"""
    log_info("Setting up user config...")
    
    USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config_file = USER_CONFIG_DIR / 'config.json'
    
    if not config_file.exists():
        # Create default config using ConfigManager
        config = ConfigManager()
        # Override with user selections if provided
        if backend:
            config.set_setting('transcription_backend', backend)
        if model:
            config.set_setting('model', model)
        
        # Apply remote configuration if provided
        if remote_config:
            for key, value in remote_config.items():
                config.set_setting(key, value)
        
        if config.save_config():
            log_success(f"Created {config_file}")
        else:
            log_error(f"Failed to create {config_file}")
    else:
        log_info(f"Config already exists at {config_file}")
        # Update existing config via ConfigManager (handles migrations, sparse save)
        try:
            config = ConfigManager()

            if backend:
                # Map old values for backward compatibility
                if backend == 'local':
                    backend = 'cpu'
                elif backend == 'remote':
                    backend = 'rest-api'
                config.set_setting('transcription_backend', backend)

            if remote_config:
                for key, value in remote_config.items():
                    config.set_setting(key, value)

            if model:
                config.set_setting('model', model)

            if config.save_config():
                log_success("Updated existing config")
            else:
                log_error("Failed to save updated config")
        except Exception as e:
            log_error(f"Failed to update config: {e}")


def show_config(show_all: bool = False):
    """Display current config"""
    try:
        if show_all:
            config = ConfigManager().get_all_settings()
        else:
            config_file = USER_CONFIG_DIR / 'config.json'
            if not config_file.exists():
                log_error("Config file not found. Run 'hyprwhspr config init' first.")
                return
            with open(config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)
        print(json.dumps(config, indent=2))
    except (json.JSONDecodeError, IOError) as e:
        log_error(f"Failed to read config: {e}")


SCHEMA_FILE = (Path(os.environ.get('HYPRWHSPR_ROOT', Path(__file__).resolve().parents[3]))
               / 'share' / 'config.schema.json')
_PROMPT_KEY = re.compile(r'whisper_prompt_[a-z]{2}')
_MODEL_KEYS = {'transcription_backend', 'model'}


def _load_schema() -> Optional[dict]:
    try:
        return json.loads(SCHEMA_FILE.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        log_error(f"Bundled config schema unavailable: {SCHEMA_FILE}")
        return None


def _known_key(schema: dict, key: str) -> bool:
    return (key in schema.get('properties', {}) and key != '$schema') or bool(_PROMPT_KEY.fullmatch(key))


def _parse_value(schema: dict, key: str, raw: str):
    """Return (value, error). JSON first (true, 2, null, "x"); else the bare string."""
    from jsonschema import Draft202012Validator
    validator = Draft202012Validator(schema)
    candidates = []
    try:
        candidates.append(json.loads(raw))
    except ValueError:
        pass
    if raw not in candidates:
        candidates.append(raw)
    error = None
    for candidate in candidates:
        errors = sorted(validator.iter_errors({key: candidate}), key=lambda e: e.path)
        if not errors:
            return candidate, None
        error = error or errors[0].message
    return None, error


def get_config_value(key: str) -> bool:
    """Print one setting as JSON: the file's value, else the default."""
    schema = _load_schema()
    if schema is None:
        return False
    if not _known_key(schema, key):
        log_error(f"Unknown config key: {key}")
        return False
    config_file = USER_CONFIG_DIR / 'config.json'
    raw = {}
    if config_file.exists():
        try:
            raw = json.loads(config_file.read_text(encoding='utf-8'))
        except (OSError, ValueError) as e:
            log_error(f"Failed to read config: {e}")
            return False
    if not isinstance(raw, dict):
        log_error("Config must be a JSON object; fix it with 'hyprwhspr config edit'.")
        return False
    effective = build_default_config()
    effective.update(normalize_legacy_config(raw)[0])  # legacy aliases resolve as the service sees them
    print(json.dumps(effective.get(key)))
    return True


def set_config_value(key: str, raw_value: str) -> bool:
    """Set one key in config.json after checking it against the schema.

    Only that key changes; the file stays sparse.
    """
    schema = _load_schema()
    if schema is None:
        return False
    if not _known_key(schema, key):
        log_error(f"Unknown config key: {key}")
        return False
    try:
        value, error = _parse_value(schema, key, raw_value)
    except ImportError:
        log_error("Install jsonschema for the CLI Python to validate settings.")
        return False
    if error:
        log_error(f"Invalid value for {key}: {error}")
        return False

    config_file = USER_CONFIG_DIR / 'config.json'
    if not config_file.exists():
        # Same path as `config init`, so first-run defaults (e.g. Nix's model) apply.
        ConfigManager(verbose=False)
    try:
        config = json.loads(config_file.read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        log_error(f"Failed to read config: {e}")
        return False
    if not isinstance(config, dict):
        log_error("Config must be a JSON object; fix it with 'hyprwhspr config edit'.")
        return False

    config[key] = value
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=config_file.parent,
                                         prefix=f'.{config_file.name}.', suffix='.tmp',
                                         delete=False) as f:
            temp_path = Path(f.name)
            json.dump(config, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, config_file)
        temp_path = None
    except OSError as e:
        log_error(f"Failed to write config: {e}")
        return False
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    log_success(f"{key} = {json.dumps(value)}")
    if key in _MODEL_KEYS or key.endswith('_model'):
        log_info("If this selects a local model, run 'hyprwhspr model download'.")
    log_info("Restart to apply: hyprwhspr systemd restart")
    return True


def edit_config():
    """Open config in editor"""
    config_file = USER_CONFIG_DIR / 'config.json'
    
    if not config_file.exists():
        log_error("Config file not found. Run 'hyprwhspr config init' first.")
        return
    
    editor = os.environ.get('EDITOR', 'nano')
    try:
        subprocess.run([editor, str(config_file)], check=True)
        log_success("Config edited")
    except Exception as e:
        log_error(f"Failed to open editor: {e}")


def configure_secondary_shortcut():
    """Configure secondary shortcut and language"""
    from rich.prompt import Prompt, Confirm
    
    config = ConfigManager()
    
    print("\n" + "="*60)
    print("Secondary Shortcut Configuration")
    print("="*60)
    print("\nConfigure a second hotkey that will use a specific language for transcription.")
    print("The primary shortcut will continue to use the default language from config.")
    print()
    
    # Check if already configured
    current_shortcut = config.get_setting('secondary_shortcut')
    current_language = config.get_setting('secondary_language')
    
    if current_shortcut:
        print(f"Current secondary shortcut: {current_shortcut}")
        if current_language:
            print(f"Current secondary language: {current_language}")
        print()
        if not Confirm.ask("Do you want to change the secondary shortcut?", default=False):
            return
    
    # Prompt for shortcut
    print("\nEnter the secondary shortcut key combination.")
    print("Examples: SUPER+ALT+I, CTRL+SHIFT+L, F11")
    print("Leave blank to disable secondary shortcut.")
    shortcut = Prompt.ask("Secondary shortcut", default=current_shortcut or "")
    
    if not shortcut or shortcut.strip() == "":
        # Disable secondary shortcut
        config.set_setting('secondary_shortcut', None)
        config.set_setting('secondary_language', None)
        config.save_config()
        log_success("Secondary shortcut disabled")
        return
    
    # Prompt for language
    print("\nEnter the language code for this shortcut.")
    print("Examples: 'it' (Italian), 'en' (English), 'fr' (French), 'de' (German), 'es' (Spanish)")
    print("Leave blank to disable secondary shortcut.")
    language = Prompt.ask("Language code", default=current_language or "")
    
    if not language or language.strip() == "":
        log_warning("Language code is required. Secondary shortcut not configured.")
        return
    
    # Validate language code (basic check - 2-3 letter code)
    language = language.strip().lower()
    if len(language) < 2 or len(language) > 3:
        log_warning("Language code should be 2-3 letters (e.g., 'it', 'en', 'fr')")
        if not Confirm.ask("Continue anyway?", default=False):
            return
    
    # Save configuration
    config.set_setting('secondary_shortcut', shortcut.strip())
    config.set_setting('secondary_language', language)
    config.save_config()
    
    log_success(f"Secondary shortcut configured: {shortcut.strip()} (language: {language})")
    print("\nNote: Restart hyprwhspr service for changes to take effect:")
    print("  systemctl --user restart hyprwhspr")
