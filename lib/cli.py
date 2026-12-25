#!/usr/bin/env python3
"""
hyprwhspr CLI - Command-line interface for managing hyprwhspr
"""

import sys
import argparse
from pathlib import Path

# Add the src directory to the Python path
src_path = Path(__file__).parent / 'src'
sys.path.insert(0, str(src_path))

# Import output control early to set verbosity
try:
    from src.output_control import OutputController, VerbosityLevel
except ImportError:
    from output_control import OutputController, VerbosityLevel

# Command handlers are imported lazily inside their dispatch branches below:
# the record command runs on every hotkey press, and importing all command
# modules eagerly costs it the full import graph (evdev, rich, installers).


def _get_version():
    import subprocess
    import json
    metadata = Path(__file__).parent.parent / 'release.json'
    if metadata.is_file():
        try:
            version = json.loads(metadata.read_text(encoding="utf-8"))['version']
            return version if isinstance(version, str) and version else 'unknown'
        except (OSError, ValueError, KeyError, TypeError):
            return 'unknown'
    try:
        result = subprocess.run(
            ['git', 'describe', '--tags', '--abbrev=7'],
            cwd=Path(__file__).parent.parent,
            capture_output=True, text=True, check=True, timeout=2
        )
        return result.stdout.strip()
    except Exception:
        return 'unknown'


class _VersionAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        print(f"{parser.prog} {_get_version()}")
        parser.exit()


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        prog='hyprwhspr',
        description='hyprwhspr - ferocious speech-to-text for Linux',
    )
    parser.add_argument('--version', action=_VersionAction, nargs=0, help='Show version and exit')
    
    # Global verbosity flags
    parser.add_argument('-q', '--quiet', action='store_true',
                       help='Quiet mode: only show errors')
    parser.add_argument('-v', '--verbose', action='store_true',
                       help='Verbose mode: show detailed output')
    parser.add_argument('--debug', action='store_true',
                       help='Debug mode: show all output including debug messages')
    parser.add_argument('--no-progress', action='store_true',
                       help='Disable progress indicators')
    parser.add_argument('--log-file', type=str, metavar='PATH',
                       help='Write all output to log file')
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # setup command
    setup_parser = subparsers.add_parser('setup', help='Full initial setup')
    setup_parser.add_argument('--python', dest='python_path', metavar='PATH',
                              help='Path to Python executable for venv (e.g., /usr/bin/python3.14)')
    setup_subparsers = setup_parser.add_subparsers(dest='setup_action', help='Setup actions')
    auto_parser = setup_subparsers.add_parser('auto', help='Automated setup')
    # Only backends omarchy_command can actually configure belong here; a value
    # it does not handle installs one backend and writes another into config.
    auto_parser.add_argument('--backend',
                             choices=['cohere-transcribe', 'faster-whisper', 'nvidia', 'vulkan', 'cpu', 'onnx-asr', 'parakeet-cpp', 'qwen3-asr'],
                             help='Backend to install (default: cohere-transcribe)')
    auto_parser.add_argument('--model', help='Model to download (default: auto for Cohere/onnx-asr; large-v3-turbo for faster-whisper on NVIDIA, base for other Whisper)')
    auto_parser.add_argument('--no-waybar', action='store_true', help='Skip bar integration (Waybar/Noctalia)')
    auto_parser.add_argument('--no-mic-osd', action='store_true', help='Disable mic-osd visualization (otherwise the current setting is kept)')
    auto_parser.add_argument('--no-systemd', action='store_true', help='Skip systemd service setup')
    auto_parser.add_argument('--compositor-bindings', '--hypr-bindings', dest='hypr_bindings', action='store_true',
                             help='Let the compositor own the shortcut (Hyprland, niri, Sway, GNOME)')
    auto_parser.add_argument('--python', dest='python_path', metavar='PATH',
                             help='Path to Python executable for venv (e.g., /usr/bin/python3.14)')

    # install command
    install_parser = subparsers.add_parser('install', help='Installation management')
    install_subparsers = install_parser.add_subparsers(dest='install_action', help='Install actions')
    install_subparsers.add_parser('auto', help=argparse.SUPPRESS)  # Hidden for backwards compatibility, use 'setup auto' instead

    repair_parser = install_subparsers.add_parser('repair', help='Repair managed installation')
    repair_parser.add_argument('--python', metavar='PATH')
    install_subparsers.add_parser('status', help='Read-only managed installation status')
    update_parser = subparsers.add_parser('update', help='Update managed application release')
    update_parser.add_argument('--version', metavar='VERSION')
    update_parser.add_argument('--python', metavar='PATH')

    # config command
    config_parser = subparsers.add_parser('config', help='Configuration management')
    config_subparsers = config_parser.add_subparsers(dest='config_action', help='Config actions')
    validate_parser = config_subparsers.add_parser('validate', help='Validate configuration without changes')
    validate_parser.add_argument('--json', action='store_true', dest='json_output')
    config_subparsers.add_parser('init', help='Create default config')
    config_get_parser = config_subparsers.add_parser('get', help='Print one setting as JSON')
    config_get_parser.add_argument('key', help='Config key, e.g. language')
    config_set_parser = config_subparsers.add_parser('set', help='Set one setting, checked against the schema')
    config_set_parser.add_argument('key', help='Config key, e.g. language')
    config_set_parser.add_argument('value', help='JSON value (true, 2, null, "en") or a bare string')
    config_show_parser = config_subparsers.add_parser('show', help='Display current config')
    config_show_parser.add_argument('--all', action='store_true', dest='show_all', help='Show all settings including defaults')
    config_subparsers.add_parser('edit', help='Open config in editor')
    config_subparsers.add_parser('secondary-shortcut', help='Configure secondary shortcut and its language')
    config_subparsers.add_parser('focused-window', help='Show focused-window identifiers for application rules')

    # waybar command
    waybar_parser = subparsers.add_parser('waybar', help='Waybar integration')
    waybar_subparsers = waybar_parser.add_subparsers(dest='waybar_action', help='Waybar actions')
    waybar_subparsers.add_parser('install', help='Add module to waybar config')
    waybar_subparsers.add_parser('remove', help='Remove module from waybar config')
    waybar_subparsers.add_parser('status', help='Check if waybar is configured')
    
    # noctalia command
    noctalia_parser = subparsers.add_parser('noctalia', help='Noctalia shell integration')
    noctalia_subparsers = noctalia_parser.add_subparsers(dest='noctalia_action', help='Noctalia actions')
    noctalia_subparsers.add_parser('install', help='Install bar widget plugin and palette theme template')
    noctalia_subparsers.add_parser('remove', help='Remove Noctalia integration')
    noctalia_subparsers.add_parser('status', help='Check if Noctalia is configured')

    # mic-osd command
    mic_osd_parser = subparsers.add_parser('mic-osd', help='Microphone visualization overlay')
    mic_osd_subparsers = mic_osd_parser.add_subparsers(dest='mic_osd_action', help='Mic-OSD actions')
    mic_osd_subparsers.add_parser('enable', help='Enable visualization during recording')
    mic_osd_subparsers.add_parser('disable', help='Disable visualization')
    mic_osd_subparsers.add_parser('status', help='Check mic-osd status')
    
    # systemd command
    systemd_parser = subparsers.add_parser('systemd', help='Systemd service management')
    systemd_subparsers = systemd_parser.add_subparsers(dest='systemd_action', help='Systemd actions')
    systemd_subparsers.add_parser('install', help='Copy service, enable, start')
    systemd_subparsers.add_parser('enable', help='Enable service')
    systemd_subparsers.add_parser('disable', help='Disable service')
    systemd_subparsers.add_parser('status', help='Show service status')
    systemd_subparsers.add_parser('restart', help='Restart service')
    
    # model command
    model_parser = subparsers.add_parser('model', help='Model management')
    model_subparsers = model_parser.add_subparsers(dest='model_action', help='Model actions')
    model_download_parser = model_subparsers.add_parser('download', help='Download model')
    model_download_parser.add_argument('name', nargs='?', default=None, help='Model name (default: configured ONNX model or base)')
    model_subparsers.add_parser('list', help='List available models')
    model_subparsers.add_parser('status', help='Check installed models')
    model_subparsers.add_parser('unload', help='Unload model from memory to free GPU resources')
    model_subparsers.add_parser('reload', help='Reload model into memory after unload')

    # status command
    status_parser = subparsers.add_parser('status', help='Overall status check')
    status_parser.add_argument('--report', action='store_true', help='Read-only diagnostic report')
    status_parser.add_argument('--json', action='store_true', dest='json_output')
    
    # validate command
    subparsers.add_parser('validate', help='Validate installation')

    # test command
    test_parser = subparsers.add_parser('test', help='Test microphone and backend connectivity')
    test_parser.add_argument('--live', action='store_true',
                            help='Record live audio instead of using test.wav')
    test_parser.add_argument('--mic-only', action='store_true',
                            help='Only test microphone, skip transcription')

    # transcribe command
    transcribe_parser = subparsers.add_parser(
        'transcribe', help='Transcribe a WAV or MP3 audio file'
    )
    transcribe_parser.add_argument('input', metavar='INPUT', help='Input .wav or .mp3 file')
    transcribe_parser.add_argument('-o', '--output', metavar='PATH',
                                   help='Write transcript to PATH instead of stdout')
    transcribe_parser.add_argument('--lang', dest='language', metavar='CODE',
                                   help='Language code for transcription (e.g., en, it, de)')
    transcribe_parser.add_argument('--clean', action='store_true',
                                   help='Apply configured dictation text cleanup')
    
    # keyboard command
    keyboard_parser = subparsers.add_parser('keyboard', help='Keyboard device management')
    keyboard_subparsers = keyboard_parser.add_subparsers(dest='keyboard_action', help='Keyboard actions')
    keyboard_subparsers.add_parser('list', help='List available keyboard devices')
    keyboard_subparsers.add_parser('test', help='Test keyboard device accessibility')
    keyboard_subparsers.add_parser('configure', help='Choose which keyboards hyprwhspr listens to (allowlist)')
    keyboard_subparsers.add_parser('detect', help='Identify a keyboard by pressing a key on it')

    # record command (for external hotkey systems)
    record_parser = subparsers.add_parser('record', help='Control recording (for external hotkeys)')
    record_subparsers = record_parser.add_subparsers(dest='record_action', help='Recording actions')
    record_start_parser = record_subparsers.add_parser('start', help='Start recording')
    record_start_parser.add_argument('--lang', dest='language', metavar='CODE',
                                     help='Language code for transcription (e.g., en, it, de)')
    record_subparsers.add_parser('stop', help='Stop recording')
    record_subparsers.add_parser('release', help='Key-up for push-to-talk bindings: stop, or latch a long hold')
    record_subparsers.add_parser('cancel', help='Cancel recording and discard audio')
    record_toggle_parser = record_subparsers.add_parser('toggle', help='Toggle recording on/off')
    record_toggle_parser.add_argument('--lang', dest='language', metavar='CODE',
                                      help='Language code for transcription (e.g., en, it, de)')
    record_capture_parser = record_subparsers.add_parser(
        'capture',
        help='Trigger recording and stream the transcription to stdout (suppresses text injection)'
    )
    record_capture_parser.add_argument('--lang', dest='language', metavar='CODE',
                                       help='Language code for transcription (e.g., en, it, de)')
    record_capture_parser.add_argument(
        '--trace-processing', action='store_true',
        help='Return raw/preprocessed text and daemon processing settings as JSON'
    )
    record_subparsers.add_parser('status', help='Show current recording status')
    record_subparsers.add_parser('copy-last', help='Copy the last dictation to the clipboard')
    record_subparsers.add_parser('paste-last', help='Paste the last dictation without auto-submit')
    record_subparsers.add_parser('clear-last', help='Forget the last dictation retained in memory')
    
    # backend command
    backend_parser = subparsers.add_parser('backend', help='Backend management')
    backend_subparsers = backend_parser.add_subparsers(dest='backend_action', help='Backend actions')
    backend_subparsers.add_parser('repair', help='Repair corrupted installation')
    backend_subparsers.add_parser('reset', help='Reset installation state')
    
    # state command
    state_parser = subparsers.add_parser('state', help='State management')
    state_subparsers = state_parser.add_subparsers(dest='state_action', help='State actions')
    state_subparsers.add_parser('show', help='Show current state')
    state_validate_parser = state_subparsers.add_parser('validate', help='Validate state consistency')
    state_reset_parser = state_subparsers.add_parser('reset', help='Reset state file')
    state_reset_parser.add_argument('--all', action='store_true', help='Also remove installations')
    
    # uninstall command
    uninstall_parser = subparsers.add_parser('uninstall', help='Remove application; preserve settings, credentials and models')
    uninstall_parser.add_argument('--purge', action='store_true', help='Also remove owned personal data')
    uninstall_parser.add_argument('--keep-models', action='store_true',
                                 help='Preserve models even with --purge; unrecorded legacy models are always preserved')
    uninstall_parser.add_argument('--remove-permissions', action='store_true',
                                 help='Remove only permissions recorded as added by installation; preserve unrecorded legacy permissions')
    uninstall_parser.add_argument('--skip-permissions', action='store_true',
                                 help='Preserve all system permissions')
    uninstall_parser.add_argument('--yes', action='store_true',
                                 help='Skip confirmation prompt (non-interactive)')
    
    args = parser.parse_args()
    
    # Set verbosity level
    if args.quiet:
        OutputController.set_verbosity(VerbosityLevel.QUIET)
    elif args.debug:
        OutputController.set_verbosity(VerbosityLevel.DEBUG)
    elif args.verbose:
        OutputController.set_verbosity(VerbosityLevel.VERBOSE)
    else:
        OutputController.set_verbosity(VerbosityLevel.NORMAL)
    
    # Set progress enabled
    if args.no_progress:
        OutputController.set_progress_enabled(False)
    
    # Set log file if specified
    if args.log_file:
        OutputController.set_log_file(Path(args.log_file))
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Route to appropriate command handler
    try:
        from installation import is_nix_install, nix_command_error, nix_summary, require_supported_backend
        ownership_error = nix_command_error(args)
        if ownership_error:
            parser.exit(1, ownership_error + '\n')
        if is_nix_install():
            if args.command == 'install' and args.install_action == 'status':
                print(f'Installation: {nix_summary()}. Update through your Nix configuration or profile.')
                return
            # Transcribe and test fail through WhisperManager; only a download
            # would fetch a model the package cannot run.
            if args.command == 'model' and args.model_action == 'download':
                import json
                from paths import CONFIG_FILE
                if CONFIG_FILE.exists():
                    config = json.loads(CONFIG_FILE.read_text(encoding='utf-8'))
                    if not isinstance(config, dict):
                        raise ValueError('Configuration must be a JSON object.')
                    require_supported_backend(config.get('transcription_backend', 'pywhispercpp'))
        if args.command == 'update' or (args.command == 'install' and args.install_action in ('repair', 'status')):
            from managed_install import main as lifecycle_main
            command = [args.command]
            if args.command == 'install':
                command.append(args.install_action)
            if getattr(args, 'version', None):
                command.extend(['--version', args.version])
            if getattr(args, 'python', None):
                command.extend(['--python', args.python])
            sys.exit(lifecycle_main(command))
        elif args.command == 'setup':
            from cli.setup import setup_command
            from cli.install import omarchy_command
            if hasattr(args, 'setup_action') and args.setup_action == 'auto':
                if not omarchy_command(args):
                    sys.exit(1)
            elif hasattr(args, 'setup_action') and args.setup_action:
                setup_parser.print_help()
                sys.exit(1)
            else:
                python_path = getattr(args, 'python_path', None)
                if setup_command(python_path=python_path) is False:
                    sys.exit(1)
        elif args.command == 'install':
            from cli.install import omarchy_command
            if not args.install_action:
                install_parser.print_help()
                sys.exit(1)
            if args.install_action == 'auto':
                if not omarchy_command(args):
                    sys.exit(1)
        elif args.command == 'config':
            if not args.config_action:
                config_parser.print_help()
                sys.exit(1)
            if args.config_action == 'validate':
                from diagnostics import run_diagnostics
                sys.exit(run_diagnostics(json_output=args.json_output))
            from cli.config import config_command
            if config_command(args.config_action, show_all=getattr(args, 'show_all', False),
                              key=getattr(args, 'key', None), value=getattr(args, 'value', None)) is False:
                sys.exit(1)
        elif args.command == 'waybar':
            if not args.waybar_action:
                waybar_parser.print_help()
                sys.exit(1)
            from cli.waybar import waybar_command
            waybar_command(args.waybar_action)
        elif args.command == 'noctalia':
            if not args.noctalia_action:
                noctalia_parser.print_help()
                sys.exit(1)
            from cli.noctalia import noctalia_command
            noctalia_command(args.noctalia_action)
        elif args.command == 'mic-osd':
            if not args.mic_osd_action:
                mic_osd_parser.print_help()
                sys.exit(1)
            from cli.mic_osd import mic_osd_command
            mic_osd_command(args.mic_osd_action)
        elif args.command == 'systemd':
            if not args.systemd_action:
                systemd_parser.print_help()
                sys.exit(1)
            from cli.systemd import systemd_command
            systemd_command(args.systemd_action)
        elif args.command == 'model':
            if not args.model_action:
                model_parser.print_help()
                sys.exit(1)
            from cli.models import model_command
            model_name = getattr(args, 'name', None)
            if not model_command(args.model_action, model_name):
                sys.exit(1)
        elif args.command == 'status':
            if args.json_output and not args.report:
                parser.error('status --json requires --report')
            if args.report:
                from diagnostics import run_diagnostics
                sys.exit(run_diagnostics(report=True, json_output=args.json_output))
            from cli.status import status_command
            status_command()
        elif args.command == 'validate':
            from cli.maintenance import validate_command
            validate_command()
        elif args.command == 'test':
            from cli.test_cmd import test_command
            test_command(
                live=getattr(args, 'live', False),
                mic_only=getattr(args, 'mic_only', False)
            )
        elif args.command == 'transcribe':
            from cli.transcribe import transcribe_command
            if not transcribe_command(
                input_path=args.input,
                output_path=getattr(args, 'output', None),
                language=getattr(args, 'language', None),
                clean=getattr(args, 'clean', False),
            ):
                sys.exit(1)
        elif args.command == 'keyboard':
            if not args.keyboard_action:
                keyboard_parser.print_help()
                sys.exit(1)
            from cli.keyboard import keyboard_command
            keyboard_command(args.keyboard_action)
        elif args.command == 'backend':
            from cli.maintenance import backend_repair_command, backend_reset_command
            if not args.backend_action:
                backend_parser.print_help()
                sys.exit(1)
            if args.backend_action == 'repair':
                backend_repair_command()
            elif args.backend_action == 'reset':
                backend_reset_command()
        elif args.command == 'state':
            from cli.maintenance import (state_show_command, state_validate_command,
                                         state_reset_command)
            if not args.state_action:
                state_parser.print_help()
                sys.exit(1)
            if args.state_action == 'show':
                state_show_command()
            elif args.state_action == 'validate':
                state_validate_command()
            elif args.state_action == 'reset':
                state_reset_command(getattr(args, 'all', False))
        elif args.command == 'record':
            from cli.record import record_command, record_capture_command, record_recovery_command
            if not args.record_action:
                record_parser.print_help()
                sys.exit(1)
            if args.record_action in ('copy-last', 'paste-last', 'clear-last'):
                record_recovery_command(args.record_action)
            elif args.record_action == 'capture':
                record_capture_command(
                    language=getattr(args, 'language', None),
                    trace_processing=getattr(args, 'trace_processing', False),
                )
            else:
                record_command(args.record_action, language=getattr(args, 'language', None))
        elif args.command == 'uninstall':
            from cli.uninstall import uninstall_command
            uninstall_command(
                keep_models=getattr(args, 'keep_models', False),
                remove_permissions=getattr(args, 'remove_permissions', False),
                skip_permissions=getattr(args, 'skip_permissions', False),
                yes=getattr(args, 'yes', False),
                purge=getattr(args, 'purge', False)
            )
    except KeyboardInterrupt:
        print("\nOperation cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
