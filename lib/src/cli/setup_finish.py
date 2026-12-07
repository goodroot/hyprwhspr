"""
The end of setup, shared by `hyprwhspr setup` and `setup auto`: model, service,
validation and the closing summary.
"""

try:
    from ..output_control import log_info, log_success, log_warning
except ImportError:
    from output_control import log_info, log_success, log_warning

from .maintenance import validate_command
from .models import download_model, download_faster_whisper_model, ensure_cohere_model
from .systemd import setup_systemd, _is_service_running_via_systemd, _is_running_manually

WHISPER_CPP_BACKENDS = ('pywhispercpp', 'cpu', 'nvidia', 'amd', 'vulkan')


class Remaining:
    """Steps left for the user. Required ones mean dictation is not usable yet."""

    def __init__(self):
        self.required = []
        self.advisory = []

    def need(self, step: str):
        self.required.append(step)

    def suggest(self, step: str):
        self.advisory.append(step)

    def __bool__(self):
        return bool(self.required or self.advisory)


def ensure_model(backend: str, model, remaining: Remaining) -> bool:
    """Download the model the service will load; other backends bring their own."""
    if backend == 'cohere-transcribe':
        ready = ensure_cohere_model(model)
        if not ready:
            remaining.need('Download the model: hyprwhspr model download')
        return ready
    if not model:
        return True
    if backend in WHISPER_CPP_BACKENDS:
        ready = download_model(model)
    elif backend == 'faster-whisper':
        ready = download_faster_whisper_model(model)
    else:
        return True
    if not ready:
        remaining.need(f'Download the model: hyprwhspr model download {model}')
    return ready


def _warn_if_stale_instance():
    if _is_service_running_via_systemd():
        log_warning("The service is running and keeps its old settings.")
        log_warning("Restart it to apply them: systemctl --user restart hyprwhspr")
    elif _is_running_manually():
        log_warning("hyprwhspr is running outside systemd. Restart it to apply the new settings.")


def start_service(requested: bool, model_ready: bool, remaining: Remaining) -> bool:
    """Start, or restart, the service once; True when it is running."""
    if not requested:
        log_info("Skipping systemd setup")
        _warn_if_stale_instance()
        return False
    if not model_ready:
        # It would only fail to load.
        log_warning("Service not started: the model is not ready")
        remaining.need('Then start the service: hyprwhspr systemd install')
        return False
    if setup_systemd('install') is not False and _is_service_running_via_systemd():
        log_success("Service running")
        return True
    remaining.need('Fix the service errors above, then run: hyprwhspr systemd install')
    return False


def validate(remaining: Remaining) -> None:
    print("\n" + "=" * 60)
    print("Validation")
    print("=" * 60 + "\n")
    if validate_command() is False:
        remaining.need('Resolve the failed checks above, then run: hyprwhspr validate')


def shortcut_label(config, bound_here: bool = False) -> str:
    if bound_here:
        return 'Super+Alt+D'
    if config.get_setting('external_bindings', False):
        return 'your desktop dictation shortcut'
    return config.get_setting('primary_shortcut', 'SUPER+ALT+D') or 'SUPER+ALT+D'


def report(remaining: Remaining, *, service_requested: bool, shortcut: str) -> bool:
    """Print the closing summary; False while a required step is left."""
    print("\n" + "=" * 60)
    if remaining:
        log_warning("Setup finished with steps remaining.")
    else:
        log_success("Setup finished.")
    print("=" * 60)
    print("\nNext steps:")
    for step in dict.fromkeys(remaining.required + remaining.advisory):
        print(f"  {step}")
    if not service_requested:
        print("  Start the service: hyprwhspr systemd install")
        print("  Or run it in a terminal: hyprwhspr")
    if remaining or not service_requested:
        print(f"  After these steps, try dictation with {shortcut}.")
    else:
        print(f"  Press {shortcut} to try recording.")
    print()
    return not remaining.required
