"""
PulseAudio/PipeWire event monitor for hyprwhspr
Uses pulsectl to detect device changes and server restarts
"""

import threading

try:
    import pulsectl
    PULSECTL_AVAILABLE = True
except ImportError:
    PULSECTL_AVAILABLE = False

RECONNECT_MAX_DELAY = 30  # seconds between tries while the server is away


class PulseAudioMonitor:
    """Monitor for PulseAudio/PipeWire events"""

    def __init__(self, on_default_change_callback=None, on_server_restart_callback=None):
        self.on_default_change = on_default_change_callback
        self.on_server_restart = on_server_restart_callback
        self._pulse = None
        self._monitor_thread = None
        self._running = False
        self._connected = False
        self._stop_event = threading.Event()
        self._default_source_name = None
        self._pending_server_check = False  # Flag to defer server_info() outside callback

        if not PULSECTL_AVAILABLE:
            print("[PULSE_MONITOR] pulsectl not available, pulse monitoring disabled")

    def is_healthy(self) -> bool:
        """Whether the event listener is connected and can keep bindings fresh."""
        return bool(
            self._running
            and self._connected
            and self._monitor_thread is not None
            and self._monitor_thread.is_alive()
        )

    def start(self) -> bool:
        """Start monitoring pulse events"""
        if not PULSECTL_AVAILABLE:
            return False

        if self._running:
            if self.is_healthy():
                return True
            self._running = False
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            print("[PULSE_MONITOR] Previous monitor thread is still stopping")
            return False
        self._monitor_thread = None
        if self._pulse is not None:
            try:
                self._pulse.close()
            except Exception:
                pass
            self._pulse = None

        try:
            self._stop_event.clear()
            # Connect to a running server; pulsectl's default would try to spawn one
            self._pulse = pulsectl.Pulse('hyprwhspr-monitor', connect=False)
            self._pulse.connect(autospawn=False)

            # Get initial default source
            try:
                server_info = self._pulse.server_info()
                self._default_source_name = server_info.default_source_name
                print(f"[PULSE_MONITOR] Initial default source: {self._default_source_name}")
            except Exception as e:
                print(f"[PULSE_MONITOR] Could not get initial default source: {e}")

            # Subscribe to pulse events
            # Subscribe to server and source events
            self._pulse.event_mask_set('server', 'source')

            # Set up event listener callback
            self._pulse.event_callback_set(self._event_callback)

            # Start event listener thread
            self._running = True
            self._connected = True
            self._monitor_thread = threading.Thread(target=self._event_loop, daemon=True)
            self._monitor_thread.start()

            print("[PULSE_MONITOR] Started monitoring for PulseAudio/PipeWire events")
            return True

        except Exception as e:
            print(f"[PULSE_MONITOR] Failed to start: {e}")
            self._running = False
            if self._pulse:
                try:
                    self._pulse.close()
                except Exception:
                    pass
                self._pulse = None
            return False

    def _event_loop(self):
        """Event listener loop (runs in daemon thread)"""
        try:
            while self._running and not self._stop_event.is_set():
                try:
                    # Listen for events (blocking call with timeout)
                    self._pulse.event_listen(timeout=1.0)

                    # Check for pending server info check (deferred from callback to avoid threading violation)
                    if (
                        self._pending_server_check
                        and self._running
                        and not self._stop_event.is_set()
                    ):
                        self._pending_server_check = False
                        self._check_default_source_change()
                except pulsectl.PulseDisconnected:
                    # Server disconnected - likely a restart
                    self._connected = False
                    print("[PULSE_MONITOR] PulseAudio server disconnected")
                    if self._running and self.on_server_restart:
                        # Run callback in separate thread
                        threading.Thread(
                            target=self.on_server_restart,
                            daemon=True
                        ).start()

                    # A closed connection can't be listened to; go on only with a new one
                    if not self._reconnect():
                        break
                except Exception as e:
                    if self._running:  # Only log if we're supposed to be running
                        print(f"[PULSE_MONITOR] Error in event loop: {e}")
                        self._stop_event.wait(1)  # Brief pause before retrying
        except Exception as e:
            print(f"[PULSE_MONITOR] Event loop crashed: {e}")
        finally:
            if threading.current_thread() is self._monitor_thread:
                self._running = False
                self._connected = False
            print("[PULSE_MONITOR] Event loop exited")

    def _reconnect(self):
        """Wait for the pulse server to return. False only when stopping."""
        delay = 2
        print("[PULSE_MONITOR] Reconnecting...")
        while self._running and not self._stop_event.is_set():
            pulse, self._pulse = self._pulse, None
            self._close_quietly(pulse)
            pulse = None
            try:
                # Wait for the server; pulsectl's default would try to spawn one
                pulse = pulsectl.Pulse('hyprwhspr-monitor', connect=False)
                pulse.connect(autospawn=False)
                pulse.event_mask_set('server', 'source')
                pulse.event_callback_set(self._event_callback)
            except Exception:
                self._close_quietly(pulse)
                if self._stop_event.wait(delay):
                    return False
                delay = min(delay * 2, RECONNECT_MAX_DELAY)
                continue

            if not self._running or self._stop_event.is_set():
                self._close_quietly(pulse)
                return False
            self._pulse = pulse
            # The default may have changed while nobody was listening
            self._check_default_source_change()
            self._connected = True
            print("[PULSE_MONITOR] Reconnected successfully")
            return True
        return False

    @staticmethod
    def _close_quietly(pulse):
        if pulse is not None:
            try:
                pulse.close()
            except Exception:
                pass

    def _event_callback(self, event):
        """Handle pulse events"""
        try:
            # Check for server events (includes default source changes)
            if event.facility == pulsectl.PulseEventFacilityEnum.server:
                # Defer server_info() check to event loop (can't call blocking operations from callback)
                self._pending_server_check = True

        except Exception as e:
            print(f"[PULSE_MONITOR] Error in event callback: {e}")

    def _check_default_source_change(self):
        """Check if default source changed (called outside event callback to avoid threading violations)"""
        try:
            server_info = self._pulse.server_info()
            new_default_source = server_info.default_source_name

            if new_default_source != self._default_source_name:
                old_default = self._default_source_name
                self._default_source_name = new_default_source
                print(f"[PULSE_MONITOR] Default source changed: {old_default} → {new_default_source}")

                if self._running and not self._stop_event.is_set() and self.on_default_change:
                    # Run callback in separate thread
                    threading.Thread(
                        target=self.on_default_change,
                        args=(new_default_source,),
                        daemon=True
                    ).start()
        except Exception as e:
            print(f"[PULSE_MONITOR] Error checking default source: {e}")

    def stop(self):
        """Stop monitoring for pulse events"""
        if (
            not self._running
            and self._pulse is None
            and not (self._monitor_thread and self._monitor_thread.is_alive())
        ):
            return

        print("[PULSE_MONITOR] Stopping...")
        self._running = False
        self._stop_event.set()

        # Wait for event loop thread to exit
        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=2.0)
        if self._monitor_thread and not self._monitor_thread.is_alive():
            self._monitor_thread = None

        # Close pulse connection
        if self._pulse:
            try:
                self._pulse.close()
            except Exception as e:
                print(f"[PULSE_MONITOR] Error closing pulse connection: {e}")
            finally:
                self._pulse = None

        print("[PULSE_MONITOR] Stopped monitoring")

    def get_default_source_name(self) -> str:
        """Get current default source name"""
        if not self._pulse:
            return None

        try:
            server_info = self._pulse.server_info()
            return server_info.default_source_name
        except Exception:
            return None
