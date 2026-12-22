"""
Recording control commands for hyprwhspr (external hotkey integration)
"""

import errno
import os
import json
import sys
import socket
import time

try:
    from ..paths import (LONGFORM_STATE_FILE, RECORDING_CONTROL_FILE,
                         RECORDING_STATUS_FILE, SOCKET_FILE)
except ImportError:
    from paths import (LONGFORM_STATE_FILE, RECORDING_CONTROL_FILE,
                       RECORDING_STATUS_FILE, SOCKET_FILE)

try:
    from ..output_control import log_info, log_success, log_error
except ImportError:
    from output_control import log_info, log_success, log_error


# How long `record start` waits for the service to confirm. A refused start
# (model loading, text still pasting) never flips the status file.
START_CONFIRM_TIMEOUT = 1.5
MAX_CAPTURE_ERROR_BYTES = 64 * 1024


def record_command(action: str, language: str = None):
    """
    Control recording via CLI - useful when keyboard grab is not possible.

    This writes to the recording control FIFO to trigger start/stop/cancel/toggle
    without requiring keyboard grab. Useful for users with:
    - External hotkey systems (KDE, GNOME, sxhkd, etc.)
    - Keyboard remappers that grab devices (Espanso, keyd, kmonad)
    - Multiple keyboard tools that conflict with grab_keys

    Args:
        action: The action to perform (start, stop, release, cancel, toggle, status)
        language: Optional language code for transcription (e.g., 'en', 'it', 'de')
    """
    import stat

    def is_recording() -> bool:
        """Whether the service is recording, by its state files."""
        try:
            if RECORDING_STATUS_FILE.read_text().strip().lower() == 'true':
                return True
        except OSError:
            pass
        # Long-form never writes the status file; it keeps a state file
        try:
            return LONGFORM_STATE_FILE.read_text().strip() == 'RECORDING'
        except OSError:
            return False

    def send_control(command: str) -> bool:
        """Send a command to the recording control FIFO"""
        if not RECORDING_CONTROL_FILE.exists():
            log_error("Recording control file not found.")
            log_error("Is the hyprwhspr service running?")
            log_info("Start it with: systemctl --user start hyprwhspr")
            return False

        # Check if it's a FIFO (named pipe)
        try:
            file_stat = RECORDING_CONTROL_FILE.stat()
            is_fifo = stat.S_ISFIFO(file_stat.st_mode)
        except Exception:
            is_fifo = False

        try:
            if is_fifo:
                # Open FIFO in non-blocking mode with timeout
                import select
                fd = os.open(str(RECORDING_CONTROL_FILE), os.O_WRONLY | os.O_NONBLOCK)
                try:
                    # Wait for FIFO to be ready for writing (service is listening)
                    _, ready, _ = select.select([], [fd], [], 2.0)
                    if not ready:
                        log_error("Service not responding (timeout waiting for FIFO)")
                        log_info("The service may be busy or not running properly")
                        return False
                    os.write(fd, (command + '\n').encode())
                finally:
                    os.close(fd)
            else:
                # Fall back to regular file write
                RECORDING_CONTROL_FILE.write_text(command + '\n')
            return True
        except OSError as e:
            if e.errno == errno.ENXIO:  # No reader on FIFO
                log_error("Service not listening on control FIFO")
                log_info("Is the hyprwhspr service running?")
                log_info("Start it with: systemctl --user start hyprwhspr")
            else:
                log_error(f"Failed to send command: {e}")
            return False
        except Exception as e:
            log_error(f"Failed to send command: {e}")
            return False

    def report_start():
        """Say "started" only once the service has."""
        # contrib/gnome-double-tap matches both messages; change them together
        deadline = time.monotonic() + START_CONFIRM_TIMEOUT
        while not is_recording():
            if time.monotonic() >= deadline:
                log_info("Start sent. The service did not confirm; check notifications.")
                return
            time.sleep(0.05)
        log_success(f"Recording started (language: {language})" if language else "Recording started")

    # Build start command with optional language
    start_cmd = f'start:{language}' if language else 'start'

    # The status file lags the daemon, so it never gates these; the daemon
    # ignores a start while recording and a stop/cancel while idle.
    if action == 'start':
        expected = not is_recording()
        if send_control(start_cmd):
            if expected:
                report_start()
            else:
                log_info("Start sent")

    elif action == 'stop':
        expected = is_recording()
        if send_control('stop'):
            if expected:
                log_success("Recording stopped")
            else:
                log_info("Stop sent")

    elif action == 'release':
        # A long push-to-talk hold may latch rather than stop, so don't claim either
        if send_control('release'):
            log_info("Release sent")

    elif action == 'cancel':
        expected = is_recording()
        if send_control('cancel'):
            if expected:
                log_success("Recording cancelled (audio discarded)")
            else:
                log_info("Cancel sent")

    elif action == 'toggle':
        if is_recording():
            if send_control('stop'):
                log_success("Recording stopped")
        else:
            if send_control(start_cmd):
                report_start()

    elif action == 'status':
        if is_recording():
            log_info("Status: Recording in progress")
        else:
            log_info("Status: Idle")

    else:
        log_error(f"Unknown action: {action}")
        log_info("Available actions: start, stop, release, cancel, toggle, status")


def record_recovery_command(action: str):
    """Request recovery once; never retry a potentially dispatched paste."""
    if action not in ('copy-last', 'paste-last', 'clear-last'):
        log_error('Unknown recovery action')
        sys.exit(1)
    request_sent = False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(15.0)
            client.connect(str(SOCKET_FILE))
            client.sendall(json.dumps({'verb': action.replace('-', '_')}).encode('utf-8') + b'\n')
            request_sent = True
            response = bytearray()
            while b'\n' not in response:
                chunk = client.recv(4096)
                if not chunk:
                    raise ValueError('No complete response; update or restart the daemon')
                response.extend(chunk)
                if len(response) > 65536:
                    raise ValueError('Invalid oversized daemon response')
            result = json.loads(response.split(b'\n', 1)[0])
            if not isinstance(result, dict) or not isinstance(result.get('ok'), bool):
                raise ValueError('Invalid daemon response; update or restart the daemon')
            if not result['ok']:
                raise ValueError(result.get('error', 'Recovery unavailable; update or restart the daemon'))
            log_success(result.get('message', 'Recovery completed'))
    except TimeoutError:
        log_error('Recovery timed out. No automatic retry was attempted.')
        if request_sent and action == 'paste-last':
            log_error('The paste may already have been dispatched; check the destination before retrying.')
        sys.exit(1)
    except (OSError, ValueError) as exc:
        log_error(f'Recovery failed: {exc}. Check that the daemon is running and up to date.')
        sys.exit(1)


def record_capture_command(language: str = None, trace_processing: bool = False):
    """
    Connect to the capture socket, trigger a recording, stream the transcription to stdout.

    Blocks until the daemon closes the connection. If daemon is idle, this self-triggers a recording via the socket.
    If daemon is already recording, this attaches to the in-flight transcription.

    Args:
      language: Language code (e.g., 'en', 'it', 'fr') or None for auto-detect
      trace_processing: Request daemon-side preprocessing diagnostics as JSON
    """

    if not SOCKET_FILE.exists():
        log_error("Capture socket not found.")
        log_error("Is the hyprwhspr service running?")
        log_error("Start it with: systemctl --user start hyprwhspr")
        sys.exit(1)

    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(str(SOCKET_FILE))
            request = "capture_trace" if trace_processing else "capture"
            if language:
                request += f":{language}"
            request += "\n"
            s.sendall(request.encode())

            prefix = b"ERROR:"
            pending = bytearray()
            streaming = False
            while True:
                chunk = s.recv(4096)
                if not streaming:
                    pending.extend(chunk)
                    if pending.startswith(prefix):
                        # A rejection is one line, possibly split across reads.
                        del pending[MAX_CAPTURE_ERROR_BYTES:]
                        newline = pending.find(b'\n')
                        truncated = newline < 0 and len(pending) >= MAX_CAPTURE_ERROR_BYTES
                        if newline < 0 and chunk and not truncated:
                            continue
                        diagnostic = pending if newline < 0 else pending[:newline]
                        msg = diagnostic[len(prefix):].decode('utf-8', errors='replace').strip()
                        if truncated:
                            msg += ' [truncated]'
                        log_error(f"Capture rejected: {msg}")
                        sys.exit(1)
                    if chunk and prefix.startswith(pending):
                        continue
                    # A mismatch (or EOF with a partial prefix) is raw output.
                    if pending:
                        sys.stdout.buffer.write(pending)
                        sys.stdout.flush()
                    pending.clear()
                    streaming = True
                    if chunk:
                        continue
                if not chunk:
                    break
                sys.stdout.buffer.write(chunk)
                sys.stdout.flush()
    except KeyboardInterrupt:
        sys.exit(130)
    except ConnectionRefusedError:
        log_error("Capture socket refused connection. Daemon may be shutting down.")
        sys.exit(1)
    except OSError as e:
        log_error(f"Capture socket error: {e}")
        sys.exit(1)
