"""
Text injector for hyprwhspr
Handles injecting transcribed text into other applications using paste strategy
"""

import os
import re
import sys
import shutil
import subprocess
import time
import threading
import json
import ast
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Dict, Any, List, Tuple

try:
    from .service_log import log
except ImportError:
    from service_log import log

try:
    from .sway_focus import REASON_TEXT, SwayIPC, is_sway_session
except ImportError:
    from sway_focus import REASON_TEXT, SwayIPC, is_sway_session

try:
    from .ydotoold_session import YdotooldSession
except ImportError:
    from ydotoold_session import YdotooldSession

try:
    from .text_script import ends_with_no_space_script
except ImportError:
    from text_script import ends_with_no_space_script

try:
    from . import keyboard_layout
except ImportError:
    import keyboard_layout


try:
    from .text_processing import (
        ProcessingContext, resolve_processing_context, preprocess_text,
        _config_setting, phrase_word as _phrase_word, line_break_length,
    )
except ImportError:
    from text_processing import (
        ProcessingContext, resolve_processing_context, preprocess_text,
        _config_setting, phrase_word as _phrase_word, line_break_length,
    )


try:
    from .llm_cleanup import cleaner_from_settings
except ImportError:
    from llm_cleanup import cleaner_from_settings

LLM_CLEANUP_SETTINGS = (
    'llm_cleanup_url', 'llm_cleanup_model', 'llm_cleanup_api_key_file',
    'llm_cleanup_timeout', 'llm_cleanup_temperature', 'llm_cleanup_reasoning_effort',
)


class _LazyPyperclip:
    """Load the optional fallback only when native clipboard tools are absent."""

    _module = None

    def _load(self):
        if self._module is not None:
            return self._module
        try:
            import pyperclip as module
        except ImportError as exc:
            raise RuntimeError(
                "clipboard fallback unavailable; install pyperclip and xclip (or xsel)"
            ) from exc

        # Avoid pyperclip's GTK fallback: mic_osd may already have selected GTK4,
        # while pyperclip requests GTK3. Prefer subprocess-only X11 backends.
        try:
            if shutil.which("xclip"):
                module.set_clipboard("xclip")
            elif shutil.which("xsel"):
                module.set_clipboard("xsel")
        except Exception:
            # Preserve pyperclip's own error for the eventual copy/paste call.
            pass
        self._module = module
        return module

    def __getattr__(self, name):
        return getattr(self._load(), name)


pyperclip = _LazyPyperclip()


# Plain-text clipboard types, most preferred first; wl-paste picks these too.
_PLAIN_TEXT_TYPES = ("text/plain;charset=utf-8", "text/plain", "UTF8_STRING", "STRING", "TEXT")


class ClipboardData(bytes):
    """Saved clipboard bytes plus the type they were read as, if known."""

    def __new__(cls, data: bytes, mime_type: Optional[str] = None):
        obj = super().__new__(cls, data)
        obj.mime_type = mime_type
        return obj


POST_TRANSCRIPTION_HOOK_CONSUMED_EXIT_CODE = 77


class _PostTranscriptionHookOutcome(Enum):
    PRESERVE = "preserve"
    REPLACE = "replace"
    CONSUME = "consume"


@dataclass(frozen=True)
class _PostTranscriptionHookResult:
    outcome: _PostTranscriptionHookOutcome
    text: str


class InjectionOutcome(Enum):
    INJECTED = "injected"    # pasted or typed into the focused app
    CONSUMED = "consumed"    # a post-transcription hook took the text
    CLIPBOARD = "clipboard"  # nothing could paste; the text waits on the clipboard
    CAPTURED = "captured"    # handed to a waiting capture client
    SKIPPED = "skipped"      # nothing to insert, or injection is off for this app
    FAILED = "failed"


# How the recording-status indicator words an outcome that is not a confirmed
# paste (desktop_notify.STATUS_DETAIL_TEXT). "Inserted" is INJECTED's alone.
OUTCOME_DETAIL = {
    InjectionOutcome.CONSUMED: 'consumed',
    InjectionOutcome.CLIPBOARD: 'clipboard',
    InjectionOutcome.CAPTURED: 'done',
    InjectionOutcome.SKIPPED: 'done',
}

_CLIPBOARD_UNSAVED = object()

# A chunk starting with one of these attaches to the previous chunk: spoken
# "comma" renders as ",", which must not follow a separating space.
_NO_SPACE_BEFORE = set(',.?!:;…)]}\n\t')
# ...and nothing follows these with a space.
_NO_SPACE_AFTER = set('([{ \n\t')


@dataclass
class _StreamSession:
    """One recording's live-typed delivery (realtime_live_typing).

    Per-dictation work - saving and restoring the clipboard, auto_submit's
    Enter, retaining text for recovery - happens once per session, not once
    per chunk. Ported from Jacob Banghart's incremental injection (#261).
    """
    context: ProcessingContext = field(default_factory=ProcessingContext)
    saved_clipboard: Any = _CLIPBOARD_UNSAVED
    last_pasted: Optional[str] = None
    last_char: str = ''
    held: List[str] = None
    raw_parts: List[str] = None
    injected_any: bool = False
    failed: bool = False
    # Text never reached the app (injection disabled for it, or no paste
    # tool): no Enter, no clipboard restore.
    not_pasted: bool = False
    # A blocked app must not expose its dictation through copy-last/paste-last.
    recovery_allowed: bool = True
    cancelled: threading.Event = field(default_factory=threading.Event)
    recovery_text: Optional[str] = None
    # Sway: the view the first chunk went to. Every later chunk and the final
    # Enter must reach the same one; once focus leaves it, delivery stops so
    # text never splits across windows. copy-last still gets all of it.
    target: Optional[Dict[str, Any]] = None
    focus_lost: bool = False
    # Everything left on the clipboard when no transport can paste.
    clipboard_text: Optional[str] = None

    def __post_init__(self):
        self.held = []
        self.raw_parts = []


DEFAULT_PASTE_KEYCODE = 47  # Linux evdev KEY_V on QWERTY
NON_XKB_INPUT_METHOD_LAYOUT = '__non_xkb_input_method__'
_UNSET_LAYOUT_VALUES = {'(unset)', 'unset', 'n/a', 'none'}

PASTE_MODE_CHORDS = {
    'ctrl_shift': 'ctrl+shift+v',
    'ctrl': 'ctrl+v',
    'super': 'super+v',
    'alt': 'alt+v',
}

WTYPE_MODIFIERS = {
    'ctrl': 'ctrl',
    'shift': 'shift',
    'super': 'logo',
    'alt': 'alt',
}

# Accepted modifier spellings -> canonical token (a key of WTYPE_MODIFIERS).
MODIFIER_ALIASES = {
    'ctrl': 'ctrl', 'control': 'ctrl',
    'shift': 'shift',
    'super': 'super', 'cmd': 'super', 'meta': 'super', 'logo': 'super',
    'alt': 'alt',
}

# wtype's `-k` resolves keys through libxkbcommon, whose keysym names are
# case-sensitive and differ from our normalized lowercase tokens (e.g. our
# "enter"/"backspace"/"pageup" are xkb "Return"/"BackSpace"/"Page_Up").
# Map the named keys; single letters and digits already match xkb keysym names.
# Function keys (f1..f24 -> F1..F24) are handled in _wtype_key_name().
WTYPE_KEY_NAMES = {
    'space': 'space',
    'tab': 'Tab',
    'enter': 'Return',
    'return': 'Return',
    'esc': 'Escape',
    'escape': 'Escape',
    'backspace': 'BackSpace',
    'delete': 'Delete',
    'home': 'Home',
    'end': 'End',
    'pageup': 'Page_Up',
    'pagedown': 'Page_Down',
    'up': 'Up',
    'down': 'Down',
    'left': 'Left',
    'right': 'Right',
    'minus': 'minus',
    'equal': 'equal',
    'comma': 'comma',
    'dot': 'period',
    'period': 'period',
    'slash': 'slash',
    'semicolon': 'semicolon',
    'apostrophe': 'apostrophe',
    'grave': 'grave',
    'leftbrace': 'bracketleft',
    'rightbrace': 'bracketright',
    'backslash': 'backslash',
}

YDOTOOL_MODIFIERS = {
    'ctrl': 29,
    'shift': 42,
    'super': 125,
    'alt': 56,
}

YDOTOOL_KEYCODES = {
    **{chr(ord('a') + i): code for i, code in enumerate([
        30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38, 50,
        49, 24, 25, 16, 19, 31, 20, 22, 47, 17, 45, 21, 44,
    ])},
    **{str(i): code for i, code in enumerate([11, 2, 3, 4, 5, 6, 7, 8, 9, 10])},
    'space': 57,
    'tab': 15,
    'enter': 28,
    'return': 28,
    'esc': 1,
    'escape': 1,
    'backspace': 14,
    'delete': 111,
    'home': 102,
    'end': 107,
    'pageup': 104,
    'pagedown': 109,
    'up': 103,
    'down': 108,
    'left': 105,
    'right': 106,
    'minus': 12,
    'equal': 13,
    'comma': 51,
    'dot': 52,
    'period': 52,
    'slash': 53,
    'semicolon': 39,
    'apostrophe': 40,
    'grave': 41,
    'leftbrace': 26,
    'rightbrace': 27,
    'backslash': 43,
    'capslock': 58,
    'leftctrl': 29,
    'rightctrl': 97,
    'leftshift': 42,
    'rightshift': 54,
    'leftalt': 56,
    'rightalt': 100,
    'leftmeta': 125,
    'rightmeta': 126,
    'leftsuper': 125,
    'rightsuper': 126,
}

FKEY_CODES = {
    **{f'f{i}': 58 + i for i in range(1, 11)},
    'f11': 87,
    'f12': 88,
    **{f'f{i}': 183 + (i - 13) for i in range(13, 25)},
}

class TextInjector:
    """Handles injecting text into focused applications"""

    _LAYOUT_CACHE_TTL_S = 1.0
    # The live-typed dictation in progress (realtime_live_typing).
    _stream: Optional[_StreamSession] = None
    # Sway IPC when Sway is the captured desktop; None everywhere else.
    _sway: Optional[SwayIPC] = None
    # xdotool can reach XWayland views on Sway, never native ones.
    sway_xdotool_available = False

    def __init__(self, config_manager=None):
        # Configuration
        self.config_manager = config_manager
        self._delivery_lock = threading.RLock()
        self._stream_lock = threading.Lock()
        self._stream = None
        self._clipboard_lock = threading.RLock()
        self._last_text_lock = threading.Lock()
        self._last_text = None
        self._clipboard_generation = 0

        # Detect available injectors once for the active display protocol.
        self.session_type = os.environ.get('XDG_SESSION_TYPE', '').lower()
        if self.sway_session():
            self._sway = SwayIPC(os.environ.get('SWAYSOCK'),
                                 os.environ.get('XDG_RUNTIME_DIR', f'/run/user/{os.getuid()}'))
        self.ydotool_available = self._check_ydotool()
        self.wtype_available = not self._is_x11_session() and shutil.which('wtype') is not None
        self.xdotool_available = self._is_x11_session() and shutil.which('xdotool') is not None
        self.sway_xdotool_available = (self._sway is not None and bool(os.environ.get('DISPLAY'))
                                       and shutil.which('xdotool') is not None)
        self._hyprland_shortcut_syntax = None
        self._warned_invalid_ydotool_modifier_overrides = set()

        # Private ydotoold instance (lazily started on first uinput-fallback use, so
        # wtype-only sessions never spawn it). Replaces the old shared/managed
        # ydotool.service: hyprwhspr owns this daemon on its own socket.
        self._ydotoold = YdotooldSession()
        self._atspi_unavailable = False
        self._warned_focused_window_unavailable = False

        if self._use_hyprland_ydotool() and not self.ydotool_available:
            log("⚠️  hyprland_paste_backend='ydotool' requires both ydotool and ydotoold. "
                "Install them or set hyprland_paste_backend='auto'; paste will fail until corrected.")
        elif (
            not self.ydotool_available
            and not self.wtype_available
            and not self.xdotool_available
            and not self._is_hyprland_session()
        ):
            log("⚠️  No injection backend found. Install wtype or ydotool on Wayland, or xdotool on X11.")
        elif not self._is_x11_session() and not self.wtype_available and self.ydotool_available:
            log("ℹ️  wtype not found. Falling back to ydotool for paste hotkey injection.")

    @staticmethod
    def sway_session():
        return is_sway_session()

    def _check_ydotool(self) -> bool:
        """Check if ydotool is usable (both the client and the ydotoold daemon)."""
        return YdotooldSession.is_available()

    def _is_x11_session(self) -> bool:
        """Use the display protocol captured when this injector was initialized."""
        session_type = getattr(self, 'session_type', os.environ.get('XDG_SESSION_TYPE', '').lower())
        return session_type == 'x11'

    def _is_hyprland_session(self) -> bool:
        """Return whether this is an active Hyprland Wayland session with IPC."""
        # A HYPRLAND_INSTANCE_SIGNATURE left over from an earlier session must
        # not route a Sway session through hyprctl.
        if self._sway is not None or self._is_x11_session() or shutil.which('hyprctl') is None:
            return False
        if os.environ.get('HYPRLAND_INSTANCE_SIGNATURE'):
            return True
        desktop_values = (
            os.environ.get('XDG_CURRENT_DESKTOP', ''),
            os.environ.get('XDG_SESSION_DESKTOP', ''),
            os.environ.get('DESKTOP_SESSION', ''),
        )
        return any(
            token.strip().lower() == 'hyprland'
            for value in desktop_values
            for token in re.split(r'[:;,]', value)
        )

    def _run_ydotool(self, args, timeout):
        """Run a ydotool client command against our private ydotoold daemon.

        Ensures the daemon is running and points the client at our private socket
        via YDOTOOL_SOCKET. Returns the CompletedProcess, or None if the daemon
        could not be started (callers degrade gracefully).
        """
        if not self._ydotoold.ensure_running():
            log("ydotoold failed to become ready; check /dev/uinput permissions and the hyprwhspr journal.")
            return None
        return subprocess.run(
            ['ydotool', *args],
            capture_output=True,
            timeout=timeout,
            env=self._ydotoold.socket_env(),
        )

    def close(self):
        """Tear down the private ydotoold daemon. Idempotent; safe to call on exit."""
        ydotoold = getattr(self, '_ydotoold', None)
        if ydotoold is not None:
            ydotoold.close()

    def _get_paste_keycode(self) -> int:
        """
        Get the Linux evdev keycode used for the 'V' part of paste chords.

        ydotool's `key` command sends raw keycodes (physical keys). On non-QWERTY
        layouts, KEY_V (47) may not map to a keysym 'v', so Ctrl+KEY_V won't paste.
        Users can set either:
        - `paste_keycode_wev`: the Wayland/XKB keycode printed by `wev` (we subtract 8)
        - `paste_keycode`: the Linux evdev keycode directly (advanced)
        """
        keycode = DEFAULT_PASTE_KEYCODE
        if self.config_manager:
            wev_keycode = self.config_manager.get_setting('paste_keycode_wev', None)
            if wev_keycode is not None:
                try:
                    # wev reports Wayland/XKB keycodes, which are typically evdev+8
                    wev_keycode_int = int(wev_keycode)
                    converted = wev_keycode_int - 8
                    return converted if converted > 0 else DEFAULT_PASTE_KEYCODE
                except Exception:
                    # If parsing fails, fall back to evdev keycode setting
                    pass

            keycode = self.config_manager.get_setting('paste_keycode', DEFAULT_PASTE_KEYCODE)

        try:
            keycode_int = int(keycode)
            return keycode_int if keycode_int > 0 else DEFAULT_PASTE_KEYCODE
        except Exception:
            return DEFAULT_PASTE_KEYCODE

    def _has_custom_paste_keycode(self) -> bool:
        """Return True when config indicates a non-QWERTY paste key workaround."""
        if not self.config_manager:
            return False

        wev_keycode = self.config_manager.get_setting('paste_keycode_wev', None)
        if wev_keycode is not None:
            try:
                return int(wev_keycode) - 8 != DEFAULT_PASTE_KEYCODE
            except Exception:
                return True

        paste_keycode = self.config_manager.get_setting('paste_keycode', DEFAULT_PASTE_KEYCODE)
        try:
            return int(paste_keycode) != DEFAULT_PASTE_KEYCODE
        except Exception:
            return True

    def _read_active_layout(self) -> Tuple[str, str]:
        """Best-effort active XKB layout and variant, lowercased: ('pl', 'dvorak').

        Returns ('', '') when undetectable, NON_XKB_INPUT_METHOD_LAYOUT when
        GNOME's active source is an input method rather than an XKB layout.
        Tries, in order: GNOME input-sources (the most-recently-used source is
        the active one), `localectl`, then XKB_DEFAULT_LAYOUT. The variant
        counts as much as the layout: pl(dvorak) shares nothing with pl.
        """
        try:
            out = subprocess.run(
                ['gsettings', 'get', 'org.gnome.desktop.input-sources', 'mru-sources'],
                capture_output=True, text=True, timeout=2,
            )
            if out.returncode == 0:
                sources = []
                try:
                    parsed = ast.literal_eval(out.stdout.strip())
                    if isinstance(parsed, list):
                        sources = [
                            item for item in parsed
                            if isinstance(item, tuple) and len(item) >= 2
                        ]
                except Exception:
                    sources = re.findall(r"\('([^']+)',\s*'([^']+)'\)", out.stdout)
                if sources:
                    source_type, source_id = sources[0][0], sources[0][1]
                    if source_type == 'xkb':
                        # 'pl+dvorak' -> ('pl', 'dvorak')
                        layout, _, variant = source_id.lower().partition('+')
                        return layout, variant
                    return NON_XKB_INPUT_METHOD_LAYOUT, ''
        except Exception:
            pass
        try:
            out = subprocess.run(['localectl', 'status'], capture_output=True, text=True, timeout=2)
            if out.returncode == 0:
                m = re.search(r'X11 Layout:[^\S\n]*([^\s,]+)', out.stdout)
                if m:
                    layout = m.group(1).lower()
                    if layout not in _UNSET_LAYOUT_VALUES:
                        return layout, self._first_localectl_variant(out.stdout)
        except Exception:
            pass
        env_layout = os.environ.get('XKB_DEFAULT_LAYOUT', '')
        if env_layout:
            variant = os.environ.get('XKB_DEFAULT_VARIANT', '')
            return (
                env_layout.split(',')[0].strip().lower(),
                variant.split(',')[0].strip().lower(),
            )
        return '', ''

    @staticmethod
    def _first_localectl_variant(status_output: str) -> str:
        """The `X11 Variant:` line of `localectl status`, '' when absent/unset."""
        # [^\S\n]* so an empty variant line does not swallow the next one.
        m = re.search(r'X11 Variant:[^\S\n]*([^\s,]*)', status_output)
        if not m:
            return ''
        variant = m.group(1).lower()
        return '' if variant in _UNSET_LAYOUT_VALUES else variant

    def _detect_active_layout(self) -> Tuple[str, str]:
        """Return the active layout/variant using a short cache to avoid stalls."""
        now = time.monotonic()
        cache_time = getattr(self, '_layout_cache_time', None)
        if cache_time is not None and now - cache_time < self._LAYOUT_CACHE_TTL_S:
            return getattr(self, '_layout_cache_value', ('', ''))

        detected = self._read_active_layout()
        self._layout_cache_value = detected
        self._layout_cache_time = now
        return detected

    def _layout_is_type_safe(self) -> bool:
        """True when `ydotool type` would emit ASCII verbatim on this layout.

        ydotool holds a built-in US keycode table, so we ask the compiled keymap
        whether ASCII sits where US puts it rather than keeping a list of country
        codes — pl and pl(dvorak) sit on opposite sides of that line.
        Conservative toward the status quo: an undetectable layout keeps direct
        typing, and without xkbcli we fall back to the name check.
        """
        layout, variant = self._detect_active_layout()
        if layout == '':
            return True
        if layout == NON_XKB_INPUT_METHOD_LAYOUT:
            return False

        matches_us = keyboard_layout.ascii_positions_match_us(layout, variant)
        if matches_us is not None:
            return matches_us
        return layout == 'us' and not variant

    def _force_clipboard_paste(self) -> bool:
        """User override (config `prefer_clipboard_paste`): always use verbatim
        clipboard paste, never direct typing."""
        if not self.config_manager:
            return False
        return bool(self.config_manager.get_setting('prefer_clipboard_paste', False))

    def _sway_x11_focused(self, expected) -> bool:
        """Whether X11 confirms the expected XWayland window is active.

        A missing window ID or a failed query is not a confirmation.
        """
        window_id = expected.get('x11_window_id')
        if type(window_id) is not int or window_id <= 0:
            return False
        try:
            active = subprocess.run(['xdotool', 'getactivewindow'],
                                    capture_output=True, text=True, timeout=0.5)
            return active.returncode == 0 and int(active.stdout.strip()) == window_id
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return False

    # (command, source, probe only when installed). niri is always probed, as before.
    _NIRI_STYLE_FOCUS_PROBES = (
        (('niri', 'msg', '--json', 'focused-window'), 'niri', False),
        (('umbriel', 'focused-window', '--json'), 'umbriel', True),
    )

    @staticmethod
    def _niri_style_focused_window(command, source) -> Optional[Dict[str, Any]]:
        """Ask a niri-style IPC for the focused window: JSON with app_id and title."""
        try:
            result = subprocess.run(list(command), capture_output=True, text=True, timeout=0.5)
            if result.returncode == 0:
                window = json.loads(result.stdout)
                app_id = window.get('app_id') if isinstance(window, dict) else None
                if app_id:
                    return {'class': app_id, 'title': window.get('title', ''), 'source': source}
        except Exception:
            pass
        return None

    def _get_active_window_info(self) -> Optional[Dict[str, Any]]:
        """Get active window info, trying multiple compositor APIs."""
        # WHY: under Sway, XWayland's last active window can be stale while a
        # native Wayland terminal is focused. Never fall through on IPC failure.
        if self._sway is not None:
            return self._sway.lookup()[0]

        # niri, and compositors that mirror its IPC (Umbriel)
        for command, source, needs_install in self._NIRI_STYLE_FOCUS_PROBES:
            if needs_install and not shutil.which(command[0]):
                continue
            window = self._niri_style_focused_window(command, source)
            if window is not None:
                return window

        # Hyprland
        try:
            result = subprocess.run(
                ['hyprctl', 'activewindow', '-j'],
                capture_output=True, text=True, timeout=0.5
            )
            if result.returncode == 0:
                window = json.loads(result.stdout)
                if isinstance(window, dict):
                    window.setdefault('source', 'hyprland')
                return window
        except Exception:
            pass

        # X11 / XWayland fallback (works on GNOME, KDE, etc. when XWayland is running)
        if shutil.which('xdotool') and shutil.which('xprop'):
            try:
                id_result = subprocess.run(
                    ['xdotool', 'getactivewindow'],
                    capture_output=True, text=True, timeout=0.5
                )
                if id_result.returncode == 0:
                    window_id = id_result.stdout.strip()
                    prop_result = subprocess.run(
                        ['xprop', '-id', window_id, 'WM_CLASS'],
                        capture_output=True, text=True, timeout=0.5
                    )
                    if prop_result.returncode == 0:
                        # WM_CLASS(STRING) = "ptyxis", "io.gitlab.ptyxis.Ptyxis"
                        # Use the second (instance) class which is more specific
                        matches = re.findall(r'"([^"]+)"', prop_result.stdout)
                        if matches:
                            wm_class = matches[-1] if len(matches) >= 2 else matches[0]
                            return {'class': wm_class, 'source': 'xwayland'}
            except Exception:
                pass

        # Do not probe AT-SPI outside a graphical session.
        if not os.environ.get('WAYLAND_DISPLAY') and not os.environ.get('DISPLAY'):
            return None

        # AT-SPI fallback for native Wayland compositors (GNOME, KDE, etc.)
        # Run this in a child process: dbind/AT-SPI can abort the interpreter when
        # the accessibility bus is unavailable, bypassing Python exception handling.
        if getattr(self, '_atspi_unavailable', False):
            return None

        try:
            code = r'''
import json
import sys

try:
    import gi
    gi.require_version('Atspi', '2.0')
    from gi.repository import Atspi
    Atspi.init()
    desktop = Atspi.get_desktop(0)
    for i in range(desktop.get_child_count()):
        app = desktop.get_child_at_index(i)
        if app is None:
            continue
        for j in range(app.get_child_count()):
            window = app.get_child_at_index(j)
            if window is None:
                continue
            if window.get_state_set().contains(Atspi.StateType.ACTIVE):
                name = None
                try:
                    pid = app.get_process_id()
                    if pid > 0:
                        with open(f'/proc/{pid}/comm') as f:
                            name = f.read().strip().lower()
                except Exception:
                    pass
                if not name:
                    name = (app.get_name() or '').lower()
                if name:
                    print(json.dumps({'class': name, 'source': 'at-spi'}))
                    sys.exit(0)
    sys.exit(2)
except Exception:
    sys.exit(1)
'''
            result = subprocess.run(
                [sys.executable, '-c', code],
                capture_output=True, text=True, timeout=0.7,
            )
            if result.returncode == 0 and result.stdout.strip():
                return json.loads(result.stdout)
            if result.returncode != 2:
                self._atspi_unavailable = True
        except Exception:
            self._atspi_unavailable = True
            pass

        return None

    @staticmethod
    def _normalize_window_identifier(value: Any) -> str:
        """Normalize app/window identifiers for config matching."""
        text = str(value or '').strip().lower()
        if text.endswith('.desktop'):
            text = text[:-len('.desktop')]
        text = re.sub(r'[^a-z0-9]+', '-', text).strip('-')
        return text

    @classmethod
    def focused_window_identifiers(cls, window_info: Optional[Dict[str, Any]]) -> List[str]:
        """Return stable-ish identifiers that application config rules can match."""
        if not window_info:
            return []

        raw_values = []
        for key in ('class', 'app_id', 'initialClass', 'initialTitle'):
            value = window_info.get(key)
            if value:
                raw_values.append(value)
                if isinstance(value, str):
                    stable_value = value[:-len('.desktop')] if value.endswith('.desktop') else value
                    if '.' in stable_value:
                        raw_values.append(stable_value.rsplit('.', 1)[-1])

        title = window_info.get('title')
        if title:
            raw_values.append(title)
            for part in re.split(r'\s+[-–—]\s+', str(title)):
                raw_values.append(part)

        identifiers = []
        seen = set()
        for value in raw_values:
            ident = cls._normalize_window_identifier(value)
            if ident and ident not in seen:
                identifiers.append(ident)
                seen.add(ident)
        return identifiers

    def _get_application_rule(self, window_info: Optional[Dict[str, Any]]):
        """Return (identifier, rule) for the first matching application rule."""
        if not self.config_manager:
            return None, None
        applications = self.config_manager.get_setting('applications', {})
        if not isinstance(applications, dict) or not applications:
            return None, None

        normalized_rules = {}
        for key, rule in applications.items():
            ident = self._normalize_window_identifier(key)
            if ident:
                normalized_rules[ident] = rule

        for ident in self.focused_window_identifiers(window_info):
            if ident in normalized_rules:
                return ident, normalized_rules[ident]
        return None, None

    def _is_terminal(self, window_info: Optional[Dict[str, Any]] = None) -> bool:
        """Check if focused window is a terminal emulator."""
        if window_info is None:
            window_info = self._get_active_window_info()
        if not window_info:
            return False
        window_class = window_info.get('class', '').lower()
        window_identifiers = {window_class}
        if window_class.endswith('.desktop'):
            window_identifiers.add(window_class[:-len('.desktop')])
        if '.' in window_class:
            window_identifiers.add(window_class.rsplit('.', 1)[-1])

        terminals = {
            'ghostty', 'com.mitchellh.ghostty',
            'kitty',
            'wezterm', 'org.wezfurlong.wezterm',
            'alacritty', 'org.alacritty.alacritty',
            'foot',
            'konsole', 'org.kde.konsole',
            'gnome-terminal', 'org.gnome.terminal',
            'ptyxis', 'org.gnome.ptyxis', 'io.gitlab.ptyxis.ptyxis',
            'xfce4-terminal',
            'terminator',
            'tilix',
            'urxvt',
            'xterm',
            'st-256color',
            'sakura',
            'guake',
            'yakuake',
            'terminology',
            'cool-retro-term',
            'contour',
            'rio',
            'warp',
            'tabby',
            'hyper',
        }
        return bool(window_identifiers & terminals)

    def _detect_paste_mode(self, window_info: Optional[Dict[str, Any]] = None) -> str:
        """Auto-detect paste key combo. Terminals → Ctrl+Shift+V, else → Ctrl+V."""
        if self._is_terminal(window_info):
            return 'ctrl_shift'
        return 'ctrl'

    def _active_window_lookup_needed(self) -> bool:
        """True when injection actually consumes the focused-window identity.

        The window class feeds (a) per-application paste rules and (b) paste-mode
        auto-detection (terminal → Ctrl+Shift+V). When neither applies, the lookup
        result is unused — skipping it avoids spawning the AT-SPI probe subprocess
        on GNOME/KDE native-Wayland windows (no cost on Hyprland, which never
        reaches that branch).
        """
        if not self.config_manager:
            return True
        applications = self.config_manager.get_setting('applications', {})
        if isinstance(applications, dict) and applications:
            return True
        if self.config_manager.get_setting('paste_mode', None):
            return False  # explicit paste_mode — no auto-detect, no class needed
        if self.config_manager.get_setting('shift_paste', None) is not None:
            return False  # legacy explicit override — no auto-detect
        return True  # auto-detect path needs the window class

    def _chord_is_usable(self, chord: str, window_info=None) -> bool:
        """True if `chord` resolves to keys for at least one available backend."""
        parsed = self._parse_key_chord(PASTE_MODE_CHORDS.get(chord, chord))
        if not parsed:
            return False
        _modifiers, key = parsed
        xdotool = getattr(self, 'xdotool_available', False) or bool(
            window_info and window_info.get('xwayland') and self.sway_xdotool_available)
        if xdotool and self._wtype_key_name(key) is not None:
            return True
        if self._is_hyprland_session() and self._wtype_key_name(key) is not None:
            return True
        if self.wtype_available and self._wtype_key_name(key) is not None:
            return True
        if self.ydotool_available and self._keycode_for_chord_key(key) is not None:
            return True
        # No injection backend at all → can't paste regardless; a parseable chord
        # shouldn't trigger a spurious misconfiguration warning.
        return not self.wtype_available and not self.ydotool_available and not xdotool

    def _resolve_paste_chord(self, window_info: Optional[Dict[str, Any]] = None):
        """Resolve application rule / explicit paste_mode / legacy / auto into a chord.

        Returns:
            (False, matched_identifier) when injection is disabled for the app.
            (chord_string, matched_identifier_or_None) otherwise.
        """
        matched_identifier, rule = self._get_application_rule(window_info)
        if isinstance(rule, dict) and 'auto_paste' in rule:
            auto_paste = rule.get('auto_paste')
            if auto_paste is False:
                return False, matched_identifier
            if isinstance(auto_paste, str) and auto_paste.strip():
                chord = auto_paste.strip()
                if not self._chord_is_usable(chord, window_info):
                    log(f"⚠️  Ignoring unusable auto_paste chord {chord!r} for app "
                          f"'{matched_identifier}'. Use a form like 'ctrl+v' or 'ctrl+y'; "
                          f"text will be left on the clipboard.")
                return chord, matched_identifier

        paste_mode = None
        if self.config_manager:
            paste_mode = self.config_manager.get_setting('paste_mode', None)
        if not paste_mode:
            shift_paste = self.config_manager.get_setting('shift_paste', None) if self.config_manager else None
            if shift_paste is not None:
                paste_mode = 'ctrl_shift' if shift_paste else 'ctrl'
            else:
                paste_mode = self._detect_paste_mode(window_info)
        chord = PASTE_MODE_CHORDS.get(paste_mode, paste_mode)
        # Auto-detected modes ('ctrl'/'ctrl_shift') always resolve; only an
        # explicitly-configured paste_mode can be unusable here.
        if not self._chord_is_usable(chord, window_info):
            log(f"⚠️  Configured paste_mode {paste_mode!r} is not a usable chord; "
                  f"text will be left on the clipboard.")
        return chord, matched_identifier

    def _clear_stuck_modifiers(self):
        """
        Clear any stuck modifier keys via ydotool uinput.
        Required after wtype paste: wtype sends Wayland modifier events, but
        ydotool's uinput layer may still consider those modifiers held, causing
        subsequent physical keypresses to behave incorrectly.

        Only runs when our ydotoold is *already* alive — there is nothing to clear
        before the daemon's first use, and we must not spawn it on wtype-only
        (wlroots) sessions just to release modifiers.
        """
        if not self.ydotool_available or not self._ydotoold.is_running():
            return

        try:
            # Release common modifier keys that might be stuck:
            # 125 = LeftMeta/Super,  126 = RightMeta/Super
            # 56  = LeftAlt,         100 = RightAlt
            # 29  = LeftCtrl,        97  = RightCtrl
            # 42  = LeftShift,       54  = RightShift
            modifier_codes = [125, 126, 56, 100, 29, 97, 42, 54]
            modifier_codes.extend(self._ydotool_modifier_keycodes().values())
            modifiers_to_clear = [f'{code}:0' for code in dict.fromkeys(modifier_codes)]
            self._run_ydotool(['key'] + modifiers_to_clear, timeout=1)
        except Exception as e:
            log(f"Warning: Could not clear stuck modifiers: {e}")

    def _parse_key_chord(self, chord: str) -> Optional[Tuple[List[str], str]]:
        """Parse a single-key chord such as ctrl+shift+v.

        Modifiers are peeled off the front (separated by '+' or '-'); whatever
        remains is the key and is never split. This keeps the convenient
        'ctrl-shift-v' spelling working while still allowing a chord whose key
        is the literal '-' (e.g. 'super+-', normalized to 'minus').
        """
        if not isinstance(chord, str):
            return None
        remainder = chord.strip().lower()
        if not remainder:
            return None

        modifiers: List[str] = []
        while True:
            m = re.match(r'([a-z]+)\s*[+-]\s*(.+)$', remainder)
            if not m:
                break
            canonical = MODIFIER_ALIASES.get(m.group(1))
            if canonical is None:
                break  # leading token isn't a modifier — the rest is the key
            if canonical not in modifiers:
                modifiers.append(canonical)
            remainder = m.group(2).strip()

        key = 'minus' if remainder == '-' else remainder
        if not key:
            return None
        # A chord must terminate in a key, not a dangling modifier (e.g. 'ctrl+shift').
        if MODIFIER_ALIASES.get(key) in WTYPE_MODIFIERS:
            return None
        return modifiers, key

    def _send_paste_keys_wtype(self, paste_chord: str) -> bool:
        """Send paste hotkey via wtype's Wayland virtual-keyboard protocol."""
        paste_chord = PASTE_MODE_CHORDS.get(paste_chord, paste_chord)
        parsed = self._parse_key_chord(paste_chord)
        if not parsed:
            return False
        modifiers, key = parsed
        key_name = self._wtype_key_name(key)
        if key_name is None:
            return False
        # Activate the device keymap before modifiers (COSMIC regression):
        # https://github.com/goodroot/hyprwhspr/issues/288
        # Use a release only: a dummy press can leak escape sequences into TUIs.
        args = ['-p', 'Insert'] if modifiers else []
        for modifier in modifiers:
            args.extend(['-M', WTYPE_MODIFIERS[modifier]])
        args.extend(['-k', key_name])
        for modifier in reversed(modifiers):
            args.extend(['-m', WTYPE_MODIFIERS[modifier]])
        try:
            result = subprocess.run(['wtype'] + args, capture_output=True, timeout=5)
            if result.returncode != 0:
                stderr = (result.stderr or b'').decode('utf-8', 'ignore')
                log(f"  wtype paste failed: {stderr}")
                return False
            return True
        except Exception as e:
            log(f"wtype paste failed: {e}")
            return False

    def _send_shortcut_hyprland(self, shortcut: str) -> bool:
        """Send a shortcut to Hyprland's active window without a virtual keyboard."""
        shortcut = PASTE_MODE_CHORDS.get(shortcut, shortcut)
        parsed = self._parse_key_chord(shortcut)
        if not parsed:
            return False
        modifiers, key = parsed
        key_name = self._wtype_key_name(key)
        if key_name is None:
            return False

        hypr_modifiers = ' + '.join(modifier.upper() for modifier in modifiers)
        lua = (
            'hl.dsp.send_shortcut({ '
            f'mods = "{hypr_modifiers}", key = "{key_name}", '
            'window = "activewindow" })'
        )
        legacy = f'{" ".join(modifier.upper() for modifier in modifiers)}, {key_name}, activewindow'
        commands = {
            'lua': ['hyprctl', 'dispatch', lua],
            'legacy': ['hyprctl', 'dispatch', 'sendshortcut', legacy],
        }
        cached = getattr(self, '_hyprland_shortcut_syntax', None)
        syntaxes = [cached] if cached in commands else []
        syntaxes.extend(syntax for syntax in ('lua', 'legacy') if syntax != cached)

        for syntax in syntaxes:
            try:
                result = subprocess.run(commands[syntax], capture_output=True, timeout=1)
            except Exception:
                result = None
            output = b'' if result is None else (
                (getattr(result, 'stdout', None) or b'')
                + (getattr(result, 'stderr', None) or b'')
            )
            if (
                result is not None
                and result.returncode == 0
                and b'invalid dispatcher' not in output.lower()
            ):
                self._hyprland_shortcut_syntax = syntax
                return True
            if syntax == cached:
                self._hyprland_shortcut_syntax = None
        return False

    def _xdotool_chord(self, chord: str) -> Optional[str]:
        """The chord as xdotool spells it, or None if xdotool cannot name it.

        xdotool takes X keysym names, the same ones wtype uses. A raw name
        like 'tab' is rejected, yet xdotool still exits 0.
        """
        parsed = self._parse_key_chord(PASTE_MODE_CHORDS.get(chord, chord))
        if not parsed:
            return None
        modifiers, key = parsed
        keysym = self._wtype_key_name(key)
        return '+'.join([*modifiers, keysym]) if keysym is not None else None

    def _send_paste_keys_xdotool(self, paste_chord: str) -> bool:
        """Send a symbolic paste chord through the native X11 input path."""
        chord = self._xdotool_chord(paste_chord)
        if chord is None:
            log(f"  xdotool cannot send {paste_chord!r}")
            return False
        try:
            result = subprocess.run(
                ['xdotool', 'key', '--clearmodifiers', chord],
                capture_output=True, timeout=5,
            )
            if result.returncode == 0:
                return True
            stderr = (result.stderr or b'').decode('utf-8', 'ignore')
            log(f"  xdotool paste failed: {stderr}")
        except Exception as e:
            log(f"xdotool paste failed: {e}")
        return False

    @staticmethod
    def _wtype_key_name(key: str) -> Optional[str]:
        """Translate a normalized chord key into the xkb keysym name wtype expects."""
        if key in WTYPE_KEY_NAMES:
            return WTYPE_KEY_NAMES[key]
        if key in FKEY_CODES:  # f1..f24 -> F1..F24
            return 'F' + key[1:]
        if len(key) == 1 and (key.isalpha() or key.isdigit()):
            return key  # single letters/digits match xkb keysym names directly
        return None

    def _keycode_for_chord_key(self, key: str) -> Optional[int]:
        if key == 'v':
            return self._get_paste_keycode()
        if key in FKEY_CODES:
            return FKEY_CODES[key]
        return YDOTOOL_KEYCODES.get(key)

    def _warn_invalid_ydotool_modifier_override(self, identifier, value):
        """Warn once for each malformed ydotool modifier override."""
        warning_key = (str(identifier), repr(value))
        warned = getattr(self, '_warned_invalid_ydotool_modifier_overrides', set())
        if warning_key in warned:
            return
        warned.add(warning_key)
        self._warned_invalid_ydotool_modifier_overrides = warned
        log(f"⚠️  Ignoring invalid ydotool_modifier_overrides entry "
            f"{identifier!r}: {value!r}; using the default modifier key.")

    @staticmethod
    def _ydotool_named_keycode(value: str) -> Optional[int]:
        """Resolve a readable physical key name to a Linux evdev keycode."""
        normalized = value.strip().lower()
        if normalized.startswith('key_'):
            normalized = normalized[4:]
        normalized = normalized.replace('_', '').replace('-', '')
        return FKEY_CODES.get(normalized, YDOTOOL_KEYCODES.get(normalized))

    def _ydotool_modifier_keycodes(self) -> Dict[str, int]:
        """Return logical modifier -> physical evdev keycodes for ydotool."""
        resolved = dict(YDOTOOL_MODIFIERS)
        if not self.config_manager:
            return resolved

        overrides = self.config_manager.get_setting('ydotool_modifier_overrides', {})
        if not isinstance(overrides, dict):
            self._warn_invalid_ydotool_modifier_override(
                'ydotool_modifier_overrides', overrides
            )
            return resolved

        for raw_modifier, value in overrides.items():
            modifier = raw_modifier.strip().lower() if isinstance(raw_modifier, str) else ''
            canonical_modifier = MODIFIER_ALIASES.get(modifier)
            if canonical_modifier not in YDOTOOL_MODIFIERS:
                self._warn_invalid_ydotool_modifier_override(raw_modifier, value)
                continue

            keycode = None
            if isinstance(value, int) and not isinstance(value, bool):
                if 0 < value <= 767:  # Linux input-event-codes.h KEY_MAX
                    keycode = value
            elif isinstance(value, str):
                stripped = value.strip()
                if stripped.isdigit():
                    numeric_keycode = int(stripped)
                    if 0 < numeric_keycode <= 767:
                        keycode = numeric_keycode
                else:
                    keycode = self._ydotool_named_keycode(value)

            if keycode is None:
                self._warn_invalid_ydotool_modifier_override(raw_modifier, value)
                continue
            resolved[canonical_modifier] = keycode

        return resolved

    def _send_paste_keys_slow(self, paste_chord: str) -> bool:
        """
        Send paste keystroke with delays between events via ydotool.
        Used for the explicit Hyprland backend and as a fallback.
        """
        self._last_ydotool_failure_explicit = False
        paste_chord = PASTE_MODE_CHORDS.get(paste_chord, paste_chord)
        parsed = self._parse_key_chord(paste_chord)
        if not parsed:
            return False
        modifiers, key = parsed
        keycode = self._keycode_for_chord_key(key)
        if keycode is None:
            return False
        modifier_keycodes = self._ydotool_modifier_keycodes()
        press_args = [f'{modifier_keycodes[modifier]}:1' for modifier in modifiers]
        release_args = [f'{modifier_keycodes[modifier]}:0' for modifier in reversed(modifiers)]

        modifiers_pressed = False

        def _key(*args, modifier_press=False):
            nonlocal modifiers_pressed
            result = self._run_ydotool(['key'] + list(args), timeout=1)
            if result is None:
                raise RuntimeError("ydotoold unavailable")
            if modifier_press:
                # Once ydotool accepted the command, some key-down events may
                # have landed even if the command ultimately reports failure.
                modifiers_pressed = True
            if result.returncode != 0:
                stderr = (result.stderr or b'').decode('utf-8', 'ignore')
                raise RuntimeError(f"ydotool key {' '.join(args)} failed: {stderr}")

        try:
            if press_args:
                _key(*press_args, modifier_press=True)
            time.sleep(0.015)
            _key(f'{keycode}:1', f'{keycode}:0')
            time.sleep(0.010)
            if release_args:
                _key(*release_args)
                modifiers_pressed = False
            return True

        except Exception as e:
            self._last_ydotool_failure_explicit = True
            log(f"Slow paste key injection failed: {e}")
            return False
        finally:
            if modifiers_pressed and release_args:
                try:
                    _key(*release_args)
                except Exception as e:
                    log(f"Warning: Could not release ydotool paste modifiers: {e}")

    def _is_gnome_wayland_session(self) -> bool:
        """Return True for Mutter/GNOME Wayland sessions where uinput chords are unreliable."""
        # sway:GNOME is common for portals/theming; it must not bypass Sway's focus guard.
        if self._sway is not None:
            return False
        session_type = os.environ.get('XDG_SESSION_TYPE', '').lower()
        if session_type and session_type != 'wayland':
            return False
        if not session_type and not os.environ.get('WAYLAND_DISPLAY'):
            return False

        desktop_values = [
            os.environ.get('XDG_CURRENT_DESKTOP', ''),
            os.environ.get('XDG_SESSION_DESKTOP', ''),
            os.environ.get('DESKTOP_SESSION', ''),
        ]
        desktop = ':'.join(desktop_values).lower()
        desktop_tokens = set(filter(None, re.split(r'[^a-z0-9]+', desktop)))
        return bool(desktop_tokens & {'gnome', 'mutter', 'pop'})

    def _type_text_ydotool(self, text: str) -> bool:
        """
        Type text directly with ydotool.

        This is slower and less layout-aware than clipboard paste on compositors
        where paste chords work, but it avoids Mutter dropping synthetic modifier
        combos from uinput devices.
        """
        if not self.ydotool_available:
            return False

        try:
            result = self._run_ydotool(
                ['type', '--key-delay', '5', '--key-hold', '5', '--', text],
                timeout=10,
            )
            if result is None or result.returncode != 0:
                stderr = (result.stderr or b'').decode('utf-8', 'ignore') if result else 'ydotoold unavailable'
                log(f"  ydotool type failed: {stderr}")
                return False
            return True
        except Exception as e:
            log(f"ydotool type injection failed: {e}")
            return False

    def _gnome_force_latin_layout(self):
        """Temporarily switch the GNOME input source to a Latin (ASCII) layout so
        the raw-keycode paste chord (Ctrl+V) resolves to keysym 'v'.

        The clipboard chord is sent as physical keycodes via ydotool, and Mutter
        translates them through the *active* XKB layout. On a non-Latin layout
        (Thai, Russian, Arabic, Greek, Hebrew, …) KEY_V has no 'v' keysym at all,
        so Ctrl+KEY_V never triggers paste and the dictated text silently fails to
        land. (This is distinct from the `paste_keycode` workaround, which only
        helps Latin layouts like Dvorak where 'v' merely moves to another key.)

        Returns the previous input-source index to restore, or None when no switch
        is needed/possible (not GNOME, no Latin source configured, already Latin).
        """
        if not self._is_gnome_wayland_session():
            return None
        try:
            import ast
            schema = 'org.gnome.desktop.input-sources'
            srcs_raw = subprocess.run(['gsettings', 'get', schema, 'sources'],
                                      capture_output=True, text=True, timeout=1).stdout.strip()
            cur_raw = subprocess.run(['gsettings', 'get', schema, 'current'],
                                     capture_output=True, text=True, timeout=1).stdout.strip()
            cur_idx = int(cur_raw.split()[-1])
            sources = ast.literal_eval(srcs_raw)  # e.g. [('xkb', 'us'), ('xkb', 'th')]
            latin = {'us', 'gb', 'dvorak', 'colemak', 'workman', 'de', 'fr', 'es',
                     'it', 'pt', 'latam', 'no', 'se', 'dk', 'fi'}
            latin_idx = None
            for i, (stype, name) in enumerate(sources):  # prefer plain 'us'
                if stype == 'xkb' and name.split('+')[0] == 'us':
                    latin_idx = i
                    break
            if latin_idx is None:
                for i, (stype, name) in enumerate(sources):
                    if stype == 'xkb' and name.split('+')[0] in latin:
                        latin_idx = i
                        break
            if latin_idx is None or latin_idx == cur_idx:
                return None
            subprocess.run(['gsettings', 'set', schema, 'current', f'uint32 {latin_idx}'], timeout=1)
            time.sleep(0.12)  # let gnome-shell apply the layout before the chord
            return cur_idx
        except Exception as e:
            log(f"  paste layout switch skipped: {e}")
            return None

    def _gnome_restore_layout(self, prev_idx):
        """Restore the input source saved by _gnome_force_latin_layout(). No-op
        when prev_idx is None."""
        if prev_idx is None:
            return
        try:
            subprocess.run(['gsettings', 'set', 'org.gnome.desktop.input-sources',
                            'current', f'uint32 {prev_idx}'], timeout=1)
        except Exception:
            pass

    def _save_clipboard(self) -> Optional[bytes]:
        """Save current clipboard contents: ClipboardData (with its type) on Wayland, else bytes or None."""
        if not self._is_x11_session() and shutil.which("wl-paste"):
            try:
                # Read one type and remember it, so restore offers the same type.
                listed = subprocess.run(["wl-paste", "--list-types"], capture_output=True, timeout=2)
                offered = listed.stdout.decode("utf-8", "replace").split() if listed.returncode == 0 else []
                # Else the first MIME type: X11 owners also list atoms such as TARGETS.
                mime_type = next((t for t in _PLAIN_TEXT_TYPES if t in offered),
                                 next((t for t in offered if "/" in t), None))
                if mime_type:
                    result = subprocess.run(
                        ["wl-paste", "--no-newline", "--type", mime_type], capture_output=True, timeout=2
                    )
                    if result.returncode == 0:
                        return ClipboardData(result.stdout, mime_type)
            except Exception:
                pass
        # Fallback: pyperclip (X11 or non-standard Wayland setups)
        try:
            text = pyperclip.paste()
            if text:
                return text.encode("utf-8")
        except Exception:
            pass
        return None

    def _try_wl_copy(self, data: bytes, mime_type: Optional[str] = None) -> Tuple[bool, Optional[str]]:
        """Try the Wayland clipboard writer and retain a useful failure detail."""
        if self._is_x11_session() or not shutil.which("wl-copy"):
            return False, None
        command = ["wl-copy"]
        if mime_type and mime_type not in _PLAIN_TEXT_TYPES:
            command += ["--type", mime_type]
        else:
            # Name text explicitly: wl-copy's content sniffing reads prose
            # starting "From " as application/mbox and then offers no text type.
            try:
                data.decode("utf-8")
                command += ["--type", "text/plain;charset=utf-8"]
            except UnicodeDecodeError:
                pass  # Binary of unknown type (images, etc.): let wl-copy infer it
        try:
            result = subprocess.run(command, input=data, timeout=2)
            if result.returncode == 0:
                return True, None
            return False, f"wl-copy exited with status {result.returncode}"
        except Exception as exc:
            return False, f"wl-copy failed: {exc}"

    def _copy_text_to_clipboard(self, text: str) -> bool:
        """Copy text and invalidate older restores only after a successful write."""
        with self._clipboard_lock:
            copied, wayland_error = self._try_wl_copy(text.encode("utf-8"))
            if copied:
                self._clipboard_generation += 1
                return True
            # Fallback: pyperclip (X11, or wl-copy present but no compositor to reach)
            try:
                pyperclip.copy(text)
                self._clipboard_generation += 1
                return True
            except Exception as e:
                detail = f" after {wayland_error}" if wayland_error else ""
                log(f"ERROR: Clipboard copy failed{detail}: {e}")
                return False

    def _clipboard_mode(self) -> str:
        """`clipboard_behavior`: 'restore' (default), 'keep' or 'clear'."""
        if not self.config_manager:
            return 'restore'
        try:
            mode = self.config_manager.get_setting('clipboard_behavior', 'restore')
        except Exception:
            return 'restore'
        if mode in ('restore', 'keep', 'clear'):
            return mode
        if not getattr(self, '_warned_invalid_clipboard_behavior', False):
            log(f"Invalid clipboard_behavior {mode!r}; using 'restore'")
            self._warned_invalid_clipboard_behavior = True
        return 'restore'

    def _clipboard_clear_delay(self) -> float:
        delay = self.config_manager.get_setting('clipboard_clear_delay', 5.0) if self.config_manager else 5.0
        if isinstance(delay, bool) or not isinstance(delay, (int, float)) or not math.isfinite(delay) or delay < 0:
            log(f"Invalid clipboard_clear_delay {delay!r}; using 5 seconds")
            return 5.0
        return float(delay)

    def _clipboard_settle_delay(self) -> float:
        """Seconds between the copy and the paste shortcut."""
        # On Hyprland and Sway, wl-copy returns once the compositor holds the
        # new clipboard. Elsewhere it may have to borrow keyboard focus for a
        # moment, and focus has to be back in the app before the shortcut.
        quick = (self._sway is not None or self._is_hyprland_session()) and shutil.which('wl-copy')
        default = 0.05 if quick else 0.15
        delay = self.config_manager.get_setting('clipboard_settle_delay') if self.config_manager else None
        if delay is None:
            return default
        if isinstance(delay, bool) or not isinstance(delay, (int, float)) or not math.isfinite(delay) or delay < 0:
            log(f"Invalid clipboard_settle_delay {delay!r}; using {default} seconds")
            return default
        return delay

    def _settle_clipboard(self, saved, text: str) -> None:
        """After a paste, restore, keep or clear the clipboard per `clipboard_behavior`."""
        mode = self._clipboard_mode()
        if mode == 'keep':
            return
        delay = self._clipboard_clear_delay()
        if mode == 'clear':
            self._clear_clipboard(text.encode("utf-8"), delay)
        else:
            self._restore_clipboard(saved, injected=text.encode("utf-8"), delay=delay)

    def _clear_clipboard(self, injected: bytes, delay: float) -> None:
        """Clear the clipboard after a delay if it still holds `injected`."""
        generation = self._clipboard_generation

        def _clear():
            time.sleep(delay)
            with self._clipboard_lock:
                if generation == self._clipboard_generation:
                    self._clear_if_holding(injected)

        threading.Thread(target=_clear, daemon=True).start()

    def _clear_if_holding(self, injected: bytes) -> None:
        """Empty the clipboard unless the user copied something since. Caller holds the lock."""
        try:
            if self._save_clipboard() != injected:
                return
            cleared = subprocess.run(["wl-copy", "--clear"], capture_output=True, timeout=2)
            if cleared.returncode != 0:
                raise OSError(f"wl-copy exited with status {cleared.returncode}")
        except Exception:
            # Mirrors _copy_text_to_clipboard's fallback writer.
            try:
                pyperclip.copy('')
            except Exception as e:
                log(f"Warning: Could not clear dictation from clipboard: {e}")

    def _restore_clipboard(self, saved: Optional[bytes], injected: Optional[bytes] = None, delay: float = 5.0):
        """Restore clipboard to saved contents after a delay (background thread).

        If `injected` is provided, the restore is skipped if the clipboard no longer
        contains the injected text — meaning the user has copied something else.
        """
        if saved is None:
            return

        generation = self._clipboard_generation

        def _restore():
            time.sleep(delay)
            # Restoration serializes clipboard I/O, but is not active delivery:
            # a recovery request may wait for it without hitting the busy gate.
            with self._clipboard_lock:
                if generation != self._clipboard_generation:
                    return
                try:
                    # Guard: if the user copied something else during the delay, don't clobber it.
                    if injected is not None:
                        current = self._save_clipboard()
                        if current != injected:
                            return

                    restored, wayland_error = self._try_wl_copy(saved, getattr(saved, "mime_type", None))
                    if not restored:
                        # Fallback: pyperclip (X11, or wl-copy present but no compositor to
                        # reach). It's text-only; only restore if the saved bytes are valid
                        # UTF-8 text. Binary clipboard data (images, etc.) cannot be
                        # round-tripped through pyperclip without corruption.
                        try:
                            pyperclip.copy(saved.decode("utf-8"))
                        except UnicodeDecodeError:
                            if wayland_error:
                                log(f"Warning: Could not restore binary clipboard: {wayland_error}")
                            # Binary data cannot safely pass through the text fallback.
                        except Exception as exc:
                            detail = f" after {wayland_error}" if wayland_error else ""
                            raise RuntimeError(f"clipboard fallback failed{detail}: {exc}") from exc
                except Exception as e:
                    log(f"Warning: Could not restore clipboard: {e}")

        threading.Thread(target=_restore, daemon=True).start()

    def _refuse_delivery(self, saved_clipboard, text: str, stream=None) -> bool:
        """Focus moved before dispatch: send nothing, take the text back.

        The new focus is unknown, so the clipboard is restored; copy-last
        still recovers the text. Live typing stops for the rest of the session.
        """
        self._withdraw_undelivered(saved_clipboard if stream is None else stream.saved_clipboard, text)
        if stream is not None:
            stream.focus_lost = True
        return False

    def _leave_on_clipboard(self, text: str, stream=None) -> None:
        """Nothing can paste: hold the dictation so far for a manual paste."""
        log("No paste transport for this window. Text is on the clipboard.")
        if stream is None:
            self._delivery_note = InjectionOutcome.CLIPBOARD
            return
        stream.not_pasted = True
        stream.clipboard_text = (stream.clipboard_text or '') + text
        if stream.clipboard_text != text:
            self._copy_text_to_clipboard(stream.clipboard_text)

    def _withdraw_undelivered(self, saved, text: str) -> None:
        """Undo a copy whose paste was refused, unless the user copied since."""
        if saved is not None and saved is not _CLIPBOARD_UNSAVED:
            self._restore_clipboard(saved, injected=text.encode("utf-8"), delay=0)
            return
        with self._clipboard_lock:
            self._clear_if_holding(text.encode("utf-8"))

    def _use_hyprland_ydotool(self) -> bool:
        if not self._is_hyprland_session():
            return False
        backend = self.config_manager.get_setting('hyprland_paste_backend', 'auto') if self.config_manager else 'auto'
        if backend not in ('auto', 'ydotool'):
            if not getattr(self, '_warned_invalid_hyprland_paste_backend', False):
                log(f"Invalid hyprland_paste_backend {backend!r}; using 'auto'")
                self._warned_invalid_hyprland_paste_backend = True
            return False
        return backend == 'ydotool'

    def _delivery_transport(self, expected_window, chord: str = 'enter') -> Optional[str]:
        """How to deliver `chord` to `expected_window`, checked right before dispatch.

        'default' is the normal backend chain. On Sway, None means focus moved
        or cannot be confirmed: send nothing. 'clipboard' means no tool can
        send it, so the text waits there for a manual paste.

        XWayland views prefer 'ydotool': uinput follows keyboard focus, like
        wtype on native windows, so a launcher opened over the app gets the
        keys. xdotool's XTest events go to the X window even then, so it is
        only the fallback, and only once X11 confirms the window is active.
        wtype keysyms are unreliable under XWayland.
        """
        if self._sway is None:
            return 'default'
        if not self._sway.focus_matches(expected_window):
            log("Sway focus changed or unknown. Nothing sent.")
            return None
        if not expected_window.get('xwayland'):
            return 'default'
        if self.ydotool_available:
            return 'ydotool'
        if not self.sway_xdotool_available or self._xdotool_chord(chord) is None:
            return 'clipboard'
        if self._sway_x11_focused(expected_window):
            return 'xdotool'
        log("X11 cannot confirm Sway XWayland focus. Nothing sent.")
        return None

    def _send_enter_ydotool(self) -> Optional[str]:
        """Press Enter through uinput; the error text, or None on success."""
        result = self._run_ydotool(['key', '28:1', '28:0'], timeout=1)  # 28 = Enter
        if result is None:
            return 'ydotoold unavailable'
        if result.returncode != 0:
            return (result.stderr or b'').decode('utf-8', 'ignore')
        return None

    def _send_enter_if_auto_submit(self, cancel_event=None, expected_window=None):
        """Send Enter key if auto_submit is enabled"""
        if not (self.config_manager and self.config_manager.get_setting('auto_submit', False)):
            return
        if cancel_event is not None and cancel_event.is_set():
            return
        try:
            transport = self._delivery_transport(expected_window)
            # Focus checks can block; cancellation may arrive meanwhile.
            if transport is None or (cancel_event is not None and cancel_event.is_set()):
                return
            if transport == 'clipboard':
                log("Sway XWayland auto-submit needs xdotool or ydotool.")
                return
            if transport == 'xdotool':
                if not self._send_paste_keys_xdotool('enter'):
                    log("Sway XWayland auto-submit failed; not retrying.")
                return
            if transport == 'ydotool':
                error = self._send_enter_ydotool()
                if error is not None:
                    log(f"Sway XWayland ydotool auto-submit failed: {error}; not retrying.")
                return
            if self._use_hyprland_ydotool():
                error = self._send_enter_ydotool() if self.ydotool_available else 'ydotool unavailable'
                if error is not None:
                    log(f"  ydotool auto_submit Enter failed: {error}; not retrying")
                return
            if self._is_x11_session() and getattr(self, 'xdotool_available', False):
                self._send_paste_keys_xdotool('enter')  # logs its own failure
            elif self._is_hyprland_session() and self._send_shortcut_hyprland('enter'):
                return
            elif cancel_event is not None and cancel_event.is_set():
                return
            elif self.ydotool_available:
                error = self._send_enter_ydotool()
                if error is not None:
                    log(f"  ydotool Enter key failed: {error}")
            elif self.wtype_available:
                enter_result = subprocess.run(
                    ['wtype', '-k', 'Return'],
                    capture_output=True, timeout=1
                )
                if enter_result.returncode != 0:
                    stderr = (enter_result.stderr or b"").decode("utf-8", "ignore")
                    log(f"  wtype Enter key failed: {stderr}")
            else:
                log("  auto_submit enabled but no key-injection tool available")
        except Exception as e:
            log(f"  auto_submit Enter key failed: {e}")

    # ------------------------ Public API ------------------------

    def stream_busy(self) -> bool:
        """Read ownership without waiting for desktop operations."""
        with self._stream_lock:
            return self._stream is not None

    def begin_stream(self, *, context=None) -> _StreamSession:
        """Reserve delivery before launching a live-typing worker."""
        if not self._delivery_lock.acquire(blocking=False):
            raise RuntimeError('Text delivery is busy')
        try:
            with self._stream_lock:
                if self._stream is not None:
                    raise RuntimeError('Text delivery is busy')
                self._stream = _StreamSession(
                    context=context or resolve_processing_context(self.config_manager))
                return self._stream
        finally:
            self._delivery_lock.release()

    def release_stream(self, session: _StreamSession) -> None:
        """Release only this worker's reservation, after cleanup."""
        with self._stream_lock:
            if self._stream is session:
                self._stream = None

    def inject_text(self, text: str, *, context=None) -> InjectionOutcome:
        """Prepare, retain and deliver one dictation at a time."""
        if self.stream_busy():
            return InjectionOutcome.FAILED
        with self._delivery_lock:
            if self.stream_busy():
                return InjectionOutcome.FAILED
            return self._prepare_and_inject_text(text, context=context)

    def inject_stream_chunk(self, session: _StreamSession, text: str, final: bool = False) -> InjectionOutcome:
        """Deliver one chunk of a dictation typed while recording.

        Chunks are joined with a separating space, except before punctuation
        and after an opening bracket or newline. Words that could begin a
        multi-word spoken command or word override ("new" of "new line") are
        held and delivered with the next chunk, so the phrase is preprocessed
        as one. `final` (a finalized segment) releases what's held, except a
        trailing "new line". The post-transcription hook doesn't run: it takes
        a whole dictation, and live typing is off while one is configured.
        """
        with self._stream_lock:
            if session is not self._stream or session.cancelled.is_set():
                return InjectionOutcome.FAILED
        with self._delivery_lock:
            if session is not self._stream or session.cancelled.is_set():
                return InjectionOutcome.FAILED
            words = session.held + text.split()
            hold = self._stream_holdback(words, final, context=session.context)
            deliver, session.held = words[:len(words) - hold], words[len(words) - hold:]
            if not deliver:
                return InjectionOutcome.INJECTED
            return self._deliver_stream_words(session, deliver)

    def end_stream(self, session: _StreamSession, submit: bool = True) -> Optional[InjectionOutcome]:
        """Finish the live-typed dictation.

        Delivers held words, adds the trailing space append_trailing_space asks
        for, retains the whole dictation for copy-last/paste-last, sends
        auto_submit's Enter once, and schedules the one clipboard restore.
        submit=False (a cancelled recording) skips the held words and the
        Enter. Returns None when nothing was typed, else the worst outcome.
        """
        if session is not self._stream:
            return InjectionOutcome.FAILED
        try:
            return self._finish_stream(session, submit)
        finally:
            try:
                if session.recovery_text is not None and session.recovery_allowed:
                    with self._last_text_lock:
                        self._last_text = self._preprocess_text(session.recovery_text, context=session.context)
            finally:
                self.release_stream(session)

    def _finish_stream(self, session, submit):
        with self._delivery_lock:
            if session is not self._stream:
                return InjectionOutcome.FAILED
            if session.held:
                if submit and not session.failed and not session.cancelled.is_set():
                    try:
                        self._deliver_stream_words(session, session.held)
                    except Exception as e:
                        session.failed = True
                        log(f'[LIVE] Held text delivery failed: {e}')
                else:
                    # Never typed, but spoken: recovery must still have it.
                    session.raw_parts.append(' '.join(session.held))
            full_text = self._preprocess_text(' '.join(session.raw_parts), context=session.context)
            if not session.injected_any:
                if session.failed and session.recovery_allowed:
                    with self._last_text_lock:
                        self._last_text = full_text
                return InjectionOutcome.FAILED if session.failed else None

            if (
                submit
                and not session.cancelled.is_set()
                and not session.failed
                and session.last_char not in _NO_SPACE_AFTER
                and self._should_append_trailing_space(full_text)
            ):
                if self._inject_via_clipboard_and_hotkey(' ', auto_submit=False, stream=session):
                    full_text += ' '
                else:
                    session.failed = True
            if session.recovery_allowed:
                with self._last_text_lock:
                    self._last_text = full_text

            if session.not_pasted:
                pass
            elif self._clipboard_mode() == 'keep':
                # Chunks paste one at a time: put the whole dictation back.
                self._copy_text_to_clipboard(full_text)
            elif (
                session.saved_clipboard is not _CLIPBOARD_UNSAVED
                and session.last_pasted is not None
            ):
                self._settle_clipboard(session.saved_clipboard, session.last_pasted)
            if submit and not session.cancelled.is_set() and not session.failed and not session.not_pasted:
                self._send_enter_if_auto_submit(cancel_event=session.cancelled, expected_window=session.target)
            if session.failed:
                return InjectionOutcome.FAILED
            if session.clipboard_text:
                return InjectionOutcome.CLIPBOARD
            if session.not_pasted:
                # Injection is off for the focused app: nothing was typed
                return InjectionOutcome.SKIPPED
            return InjectionOutcome.INJECTED

    def _deliver_stream_words(self, session: _StreamSession, words: List[str]) -> InjectionOutcome:
        if session.cancelled.is_set():
            return InjectionOutcome.FAILED
        raw = ' '.join(words)
        session.raw_parts.append(raw)
        if session.focus_lost:
            # Kept for copy-last; never typed into whatever has focus now.
            session.failed = True
            return InjectionOutcome.FAILED
        # Profiles that trim edge breaks still need leading "new line"
        # commands when a chunk continues an already pasted dictation.
        newlines = 0
        profile = session.context.profile
        if (profile is not None and not profile.preserve_edge_breaks
                and _config_setting(self.config_manager, 'symbol_replacements', True)):
            while (length := line_break_length(words, profile)):
                words = words[length:]
                newlines += 1
        processed = self._preprocess_text(' '.join(words), context=session.context,
                                          continuation=session.injected_any)
        if not processed:
            return InjectionOutcome.INJECTED
        processed = '\n' * newlines + processed
        if (
            session.injected_any
            and session.last_char not in _NO_SPACE_AFTER
            and (processed[0] not in _NO_SPACE_BEFORE
                 or (profile is not None and processed[0] in profile.space_before))
            and not ends_with_no_space_script(session.last_char)
        ):
            processed = ' ' + processed
        if self._inject_via_clipboard_and_hotkey(processed, auto_submit=False, stream=session):
            session.injected_any = True
            session.last_char = processed[-1]
            return InjectionOutcome.INJECTED
        session.failed = True
        return InjectionOutcome.FAILED

    def _stream_holdback(self, words: List[str], final: bool = False, *, context=None) -> int:
        """How many trailing words to hold for the next chunk.

        A trailing line break command is held to start the next chunk. Unless
        `final`, so is any tail that could still grow into a multi-word phrase
        that preprocessing rewrites (spoken commands, word overrides, filler).
        """
        symbols = _config_setting(self.config_manager, 'symbol_replacements', True)
        tail = [_phrase_word(w) for w in words]
        profile = (context or resolve_processing_context(self.config_manager)).profile
        commands = profile.phrases if symbols and profile is not None else ()
        command_tokens = [tuple(_phrase_word(w) for w in phrase.split()) for phrase in commands]
        complete = max((len(tokens) for tokens in command_tokens
                        if tuple(tail[-len(tokens):]) == tokens), default=0)
        phrases = []
        config = self.config_manager
        if config is not None:
            phrases.extend(config.get_word_overrides() or {})
            if config.get_filter_filler_words():
                phrases.extend(config.get_filler_words() or [])
        longest = 0
        if not final:
            for tokens in command_tokens:
                # The final "point" in "insérer un point" belongs to the
                # complete command, not to a new "point virgule" prefix.
                for k in range(min(len(tokens) - 1, len(tail)), max(longest, complete - 1), -1):
                    if tuple(tail[-k:]) == tokens[:k]:
                        longest = k
                        break
            for phrase in phrases:
                tokens = tuple(_phrase_word(w) for w in phrase.split())
                for k in range(min(len(tokens) - 1, len(tail)), 0, -1):
                    if tuple(tail[-k:]) == tokens[:k]:
                        # Overrides/fillers run first. Retain the entire
                        # overlapping command until their match is known.
                        longest = max(longest, k, complete)
                        break
            # French closing-parenthesis commands remove a recognizer comma
            # immediately before them. Keep that word with a possible command;
            # once pasted, its comma cannot be removed safely.
            if symbols and profile is not None and profile.language == 'fr':
                end = len(words) - longest
                if end and words[end - 1].endswith(',') and not (complete and not longest):
                    # Do not split a complete command ending at that comma.
                    preceding = max((len(tokens) for tokens in command_tokens
                                     if end >= len(tokens)
                                     and tuple(tail[end - len(tokens):end]) == tokens), default=1)
                    longest += preceding
        # Keep the whole trailing run, including before an unfinished phrase.
        if symbols and profile is not None:
            end = len(tail) - longest
            while end:
                length = next((len(phrase.split()) for phrase, _ in profile.line_breaks
                               if end >= len(phrase.split()) and
                               line_break_length(words[end - len(phrase.split()):end], profile)), 0)
                if not length:
                    break
                longest += length
                end -= length
        return longest

    def recover_last(self, action):
        """Recover prepared text without rerunning hooks or submitting Enter."""
        if action == 'clear_last':
            with self._last_text_lock:
                self._last_text = None
            return True, 'Last dictation cleared'
        if action not in ('copy_last', 'paste_last'):
            return False, 'Unknown recovery action'
        if self.stream_busy() or not self._delivery_lock.acquire(blocking=False):
            return False, 'Text delivery is busy; try again when it finishes'
        try:
            if self.stream_busy():
                return False, 'Text delivery is busy; try again when it finishes'
            with self._last_text_lock:
                text = self._last_text
            if text is None:
                return False, 'No saved dictation in this daemon session'
            if action == 'copy_last':
                ok = self._copy_text_to_clipboard(text)
                return ok, ('Last dictation copied' if ok else 'Could not copy last dictation')
            ok = self._inject_via_clipboard_and_hotkey(text, auto_submit=False)
            return ok, ('Last dictation delivery dispatched' if ok else 'Could not paste last dictation; try record copy-last')
        except Exception:
            return False, 'Could not recover last dictation; check clipboard and paste tools'
        finally:
            self._delivery_lock.release()

    def _prepare_and_inject_text(self, text: str, *, context=None) -> InjectionOutcome:
        """
        Inject text into the currently focused application

        Args:
            text: Text to inject

        Returns:
            InjectionOutcome.INJECTED if pasted, CONSUMED if a post-transcription
            hook consumed the transcription, FAILED otherwise
        """
        if not text or text.strip() == "":
            log("No text to inject (empty or whitespace)")
            return InjectionOutcome.SKIPPED

        processed_text = self._preprocess_text(text, context=context)
        # Filtering can empty a transcript outright -- an utterance that was
        # nothing but filler words. Pasting the trailing space alone is worse
        # than pasting nothing.
        if not processed_text:
            log("No text to inject (empty after preprocessing)")
            return InjectionOutcome.SKIPPED
        processed_text = self._clean_with_llm(processed_text)
        hook_result = self._run_post_transcription_hook(processed_text)
        if hook_result.outcome == _PostTranscriptionHookOutcome.CONSUME:
            return InjectionOutcome.CONSUMED
        processed_text = hook_result.text
        if self._should_append_trailing_space(processed_text):
            processed_text += ' '

        try:
            inject_mode = None
            if self.config_manager:
                inject_mode = self.config_manager.get_setting('inject_mode', None)

            if inject_mode in ('wtype', 'ydotool_type'):
                log(f"⚠️  inject_mode='{inject_mode}' is deprecated: direct typing drops characters at speed. "
                      f"Using clipboard+paste instead.")

            # Set by the delivery when it ends short of a paste; _delivery_lock
            # (held by inject_text) keeps it this dictation's own.
            self._delivery_note = None
            injected = self._inject_via_clipboard_and_hotkey(processed_text, retain=True)
            if not injected:
                return InjectionOutcome.FAILED
            return self._delivery_note or InjectionOutcome.INJECTED

        except Exception as e:
            log(f"Primary injection method failed: {e}")
            return InjectionOutcome.FAILED

    # ------------------------ Helpers ------------------------

    def _should_append_trailing_space(self, text: str) -> bool:
        """Whether to separate this transcription from whatever is typed next.

        A trailing space keeps English dictation from colliding with the next
        word; in CJK it is a stray character. "auto" decides from the final
        character alone, true/false override it.
        """
        if text.endswith(('\n', '\t')):
            return False
        setting = 'auto'
        if self.config_manager:
            setting = self.config_manager.get_setting('append_trailing_space', 'auto')
        if isinstance(setting, bool):
            return setting
        return not ends_with_no_space_script(text)

    def _preprocess_text(self, text: str, *, context=None, continuation=False) -> str:
        """
        Preprocess text to handle common speech-to-text corrections and remove unwanted line breaks
        """
        return preprocess_text(text, self.config_manager, context=context,
                               continuation=continuation)

    def _llm_cleaner(self):
        """The cleaner for the current llm_cleanup_* settings; rebuilt only when they change."""
        if not self.config_manager:
            return None
        lock = self.__dict__.setdefault('_llm_cleaner_lock', threading.Lock())
        signature = tuple(repr(self.config_manager.get_setting(key, None)) for key in LLM_CLEANUP_SETTINGS)
        with lock:
            if signature != getattr(self, '_llm_cleaner_signature', None):
                previous = getattr(self, '_llm_cleaner_instance', None)
                if previous is not None:
                    previous.close()
                self._llm_cleaner_instance = cleaner_from_settings(self.config_manager.get_setting)
                self._llm_cleaner_signature = signature
            return self._llm_cleaner_instance

    def warm_llm_cleanup(self) -> None:
        """Open the cleanup connection while the user is still speaking."""
        cleaner = self._llm_cleaner()
        if cleaner is not None:
            cleaner.warm()

    def _clean_with_llm(self, text: str) -> str:
        """llm_cleanup_* cleanup of `text`; the text as it was when off or on any failure."""
        cleaner = self._llm_cleaner()
        if cleaner is None:
            return text
        return cleaner.clean(text) or text

    def _run_post_transcription_hook(self, text: str) -> _PostTranscriptionHookResult:
        """Run the user's post_transcription_hook shell command.

        Stdin = text; non-empty stdout replaces it (empty stdout preserves it).
        Exit code 77 consumes the transcription without pasting it. Other errors
        preserve the original text — a broken hook must never eat a dictation.
        Env: HYPRWHSPR_MODEL, HYPRWHSPR_BACKEND. Configurable timeout (default 5s).
        """
        preserve = _PostTranscriptionHookResult(_PostTranscriptionHookOutcome.PRESERVE, text)
        if not (self.config_manager and text):
            return preserve
        cmd = self.config_manager.get_setting('post_transcription_hook', None)
        if not (isinstance(cmd, str) and cmd.strip()):
            return preserve

        timeout = self.config_manager.get_setting('post_transcription_hook_timeout', 5.0)
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or timeout <= 0 or not math.isfinite(timeout)):
            timeout = 5.0

        env = os.environ.copy()
        env['HYPRWHSPR_MODEL'] = str(self.config_manager.get_setting('model', '') or '')
        env['HYPRWHSPR_BACKEND'] = str(self.config_manager.get_setting('transcription_backend', '') or '')

        # shell=True is deliberate: the command is user-authored config, same trust
        # level as the rest of config.json, and users rely on pipes/redirects/chains.
        try:
            result = subprocess.run(
                cmd, shell=True, input=text, capture_output=True,
                text=True, timeout=timeout, env=env,
            )
        except Exception as e:
            log(f"post_transcription_hook failed: {e}")
            return preserve
        if result.returncode == POST_TRANSCRIPTION_HOOK_CONSUMED_EXIT_CODE:
            return _PostTranscriptionHookResult(_PostTranscriptionHookOutcome.CONSUME, "")
        if result.returncode != 0:
            stderr = (result.stderr or '').strip()
            log(f"post_transcription_hook exited {result.returncode}: {stderr}")
            return preserve
        out = result.stdout.rstrip("\r\n")
        if not out:
            return preserve
        return _PostTranscriptionHookResult(_PostTranscriptionHookOutcome.REPLACE, out)

    # ------------------------ Paste injection (primary method) ------------------------

    def _inject_via_clipboard_and_hotkey(
        self, text: str, auto_submit: bool = True, retain: bool = False,
        stream: Optional[_StreamSession] = None,
    ) -> bool:
        """Copy text to clipboard, then trigger the compositor-native paste path."""
        try:
            if self._sway is not None:
                window_lookup_needed = True
                window_info = self._sway_target(text, retain, stream)
                if window_info is None:
                    return False
            else:
                window_lookup_needed = self._active_window_lookup_needed()
                window_info = self._get_active_window_info() if window_lookup_needed else None
            gnome_wayland_session = self._is_gnome_wayland_session()
            paste_chord, app_match = self._resolve_paste_chord(window_info)
            if (
                not window_info
                and window_lookup_needed
                and not getattr(self, '_warned_focused_window_unavailable', False)
            ):
                log(f"⚠️  Focused-window detection failed; using resolved paste chord {paste_chord!r}.")
                self._warned_focused_window_unavailable = True
            if paste_chord is False:
                # Injection is explicitly disabled for this app. Do nothing at all —
                # no paste, no clipboard write. "Disabled" means hands off, which also
                # avoids leaking dictated text (e.g. into a password field) onto the
                # clipboard where other apps could read it.
                log(f"Injection disabled for focused app ({app_match}); leaving it untouched.")
                if stream is not None:
                    stream.not_pasted = True
                    stream.recovery_allowed = False
                else:
                    self._delivery_note = InjectionOutcome.SKIPPED
                return True

            if stream is not None and stream.cancelled.is_set():
                return False

            # Only ordinary, permitted delivery can replace recovery text.
            # Re-paste must not undo a concurrent clear-last request.
            if retain:
                with self._last_text_lock:
                    self._last_text = text

            # On GNOME/Mutter the layer-shell overlay is unavailable, so we can
            # type directly with `ydotool type` to avoid touching the clipboard.
            # But that is ONLY correct for pure-ASCII text on a layout that keeps
            # ASCII where US puts it: ydotool type assumes US keycodes and can't
            # emit non-ASCII, so a layout that moves keys (z<->y, ?-> _) or text
            # with umlauts/typographic characters comes out mangled. In those
            # cases — or with a custom paste keycode / the prefer_clipboard_paste
            # override — fall through to the layout-independent clipboard paste.
            if (
                gnome_wayland_session
                and self.ydotool_available
                and app_match is None
                and not self._has_custom_paste_keycode()
                and not self._force_clipboard_paste()
                and text.isascii()
                and self._layout_is_type_safe()
            ):
                self._clear_stuck_modifiers()
                time.sleep(0.05)
                if stream is not None and stream.cancelled.is_set():
                    return False
                typed = self._type_text_ydotool(text)
                if typed:
                    if stream is None and self._clipboard_mode() == 'keep':
                        self._copy_text_to_clipboard(text)
                    if auto_submit:
                        self._send_enter_if_auto_submit()
                    return True

            if stream is not None and stream.cancelled.is_set():
                return False
            with self._clipboard_lock:
                return self._paste_via_clipboard(
                    text, paste_chord, gnome_wayland_session, auto_submit,
                    stream=stream, expected_window=window_info)

        except Exception as e:
            log(f"Clipboard+hotkey injection failed: {e}")
            return False

    def _sway_target(self, text, retain, stream):
        """The Sway view to deliver to, or None when nothing may be sent.

        A live-typed dictation reuses its first view: each chunk is still
        checked at dispatch, without re-reading the whole tree.
        """
        if stream is not None and stream.focus_lost:
            return None
        if stream is not None and stream.target is not None:
            return stream.target
        window_info, reason = self._sway.lookup()
        if window_info is not None:
            if stream is not None:
                stream.target = window_info
            return window_info
        log(f"{REASON_TEXT[reason]}. Nothing sent.")
        # Keep recovery only when an unknown app cannot match an explicit
        # injection deny rule.
        applications = self.config_manager.get_setting('applications', {}) if self.config_manager else {}
        recovery_allowed = not (isinstance(applications, dict) and any(
            isinstance(rule, dict) and rule.get('auto_paste') is False
            for rule in applications.values()
        ))
        if stream is not None:
            stream.focus_lost = True
            stream.recovery_allowed = stream.recovery_allowed and recovery_allowed
        elif retain and recovery_allowed:
            with self._last_text_lock:
                self._last_text = text
        return None

    def _paste_via_clipboard(self, text, paste_chord, gnome_wayland_session, auto_submit, stream=None, expected_window=None):
        """Deliver while owning _clipboard_lock, excluding background restores.

        With a stream session, the clipboard is saved before its first chunk
        only - by the next chunk it holds the previous one - and restored once,
        by end_stream.
        """
        try:
            saved_clipboard = None
            if stream is None:
                saved_clipboard = self._save_clipboard()
            elif stream.saved_clipboard is _CLIPBOARD_UNSAVED:
                stream.saved_clipboard = self._save_clipboard()

            if stream is not None and stream.cancelled.is_set():
                return False

            # Copy text to clipboard
            if not self._copy_text_to_clipboard(text):
                return False
            delay = self._clipboard_settle_delay()
            if delay:
                time.sleep(delay)

            # Unless ydotool is explicitly selected, prefer the native path: xdotool on
            # X11, Hyprland's dispatcher there, or wtype on other Wayland sessions.
            # Fall back to wtype and then ydotool if native Hyprland dispatch fails.
            # ydotool key chords DO reach Mutter (uinput
            # is seen as a real device, unlike wtype's virtual-keyboard protocol
            # which Mutter blocks), so we use them on GNOME too — this is the path
            # taken when direct typing was skipped for a non-US layout / non-ASCII text.
            if stream is not None and stream.cancelled.is_set():
                return False
            # WHY: clipboard publication/settling may take seconds. Recheck focus
            # after it, at delivery time; never paste into a changed focus or
            # activate a previous window.
            transport = self._delivery_transport(expected_window, paste_chord)
            if transport is None:
                return self._refuse_delivery(saved_clipboard, text, stream)
            if transport == 'clipboard':
                self._leave_on_clipboard(text, stream)
                return True
            # Focus IPC and X11 verification can block; cancellation may arrive
            # while either check is in flight.
            if stream is not None and stream.cancelled.is_set():
                return False
            pasted = False
            hyprland_ydotool = self._use_hyprland_ydotool()
            if transport in ('xdotool', 'ydotool'):
                # Do not retry another transport after a possibly dispatched key.
                if transport == 'xdotool':
                    pasted = self._send_paste_keys_xdotool(paste_chord)
                else:
                    self._clear_stuck_modifiers()
                    pasted = self._send_paste_keys_slow(paste_chord)
                if not pasted:
                    log("Sway XWayland paste failed; not retrying another transport.")
                    return False
            elif hyprland_ydotool:
                pasted = self.ydotool_available and self._send_paste_keys_slow(paste_chord)
                if not pasted:
                    log("Hyprland ydotool paste failed; text is on the clipboard. Not trying another backend.")
                    if stream is not None:
                        stream.not_pasted = True
                    return False
            elif self._is_x11_session() and getattr(self, 'xdotool_available', False):
                pasted = self._send_paste_keys_xdotool(paste_chord)
            elif self._is_hyprland_session():
                pasted = self._send_shortcut_hyprland(paste_chord)
                if not pasted and self.wtype_available and not (stream and stream.cancelled.is_set()):
                    pasted = self._send_paste_keys_wtype(paste_chord)
                    if pasted:
                        self._clear_stuck_modifiers()
            elif self.wtype_available:
                pasted = self._send_paste_keys_wtype(paste_chord)
                if pasted:
                    # wtype sends Wayland modifier events; clear ydotool's uinput modifier
                    # state so subsequent physical keypresses are not affected.
                    self._clear_stuck_modifiers()

            if not pasted and self.ydotool_available and not (stream and stream.cancelled.is_set()):
                if self.wtype_available:
                    log(f"⚠️  wtype rejected paste chord {paste_chord!r}; falling back to ydotool.")
                else:
                    log(f"ℹ️  Dispatching paste chord {paste_chord!r} with ydotool.")
                self._clear_stuck_modifiers()
                time.sleep(0.02)
                # A failed wtype attempt took time; focus may have moved since
                # the first check. Recheck before a second transport fires.
                if self.wtype_available and self._delivery_transport(expected_window, paste_chord) is None:
                    return self._refuse_delivery(saved_clipboard, text, stream)
                # Non-Latin layouts (Thai, Russian, …) remap KEY_V, so the raw-keycode
                # Ctrl+V chord lands as the wrong keysym and paste silently fails. Force
                # a Latin layout just for the chord, then restore — the clipboard text is
                # Unicode and pastes correctly regardless of the active layout.
                _prev_layout = self._gnome_force_latin_layout()
                try:
                    if stream is None or not stream.cancelled.is_set():
                        pasted = self._send_paste_keys_slow(paste_chord)
                finally:
                    self._gnome_restore_layout(_prev_layout)

            if (
                not pasted
                and not self.wtype_available
                and not self.ydotool_available
                and not getattr(self, 'xdotool_available', False)
            ):
                # Text is clipboard-only: don't restore old clipboard (would erase it)
                # and don't auto-submit (nothing was pasted into the field).
                self._leave_on_clipboard(text, stream)
                return True

            # Only restore clipboard after successful injection — if injection failed,
            # leave dictated text on clipboard so the user can paste manually. GNOME is
            # the exception: the ydotool chord is an automatic fallback after direct
            # typing was skipped, and a failed chord should not clobber the user's
            # previous clipboard.
            if stream is not None:
                if pasted:
                    stream.last_pasted = text
            elif pasted:
                self._settle_clipboard(saved_clipboard, text)
                if auto_submit:
                    self._send_enter_if_auto_submit(expected_window=expected_window)
            elif (
                gnome_wayland_session
                and not getattr(self, '_last_ydotool_failure_explicit', False)
                and self._clipboard_mode() != 'keep'
            ):
                self._restore_clipboard(saved_clipboard, injected=text.encode("utf-8"), delay=0)

            return pasted

        except Exception as e:
            log(f"Clipboard+hotkey injection failed: {e}")
            return False
