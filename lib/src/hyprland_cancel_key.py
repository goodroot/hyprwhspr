"""
A Hyprland key that cancels a recording, bound only while one runs.

A plain key such as Escape cannot be bound for good: every app would lose it.
So the service binds it when recording starts and unbinds it when recording
ends. The bind carries DESCRIPTION, which is how a bind this service left
behind (a crash mid-recording) is told apart from one the user made: ours is
removed at start, theirs is never touched.

Lua configs (Hyprland 0.55+) accept only `hyprctl eval`; hyprlang configs only
`hyprctl keyword`. Each change tries eval first and falls back to keyword.
"""

import json
import shlex
import subprocess
import threading

try:
    from .service_log import log
except ImportError:
    from service_log import log


DESCRIPTION = 'hyprwhspr: cancel recording'
HYPRCTL_TIMEOUT = 2.0


def cancel_command(control_path) -> str:
    """Shell command that asks the service to cancel; gives up when nothing reads the FIFO."""
    write = f'echo cancel > {shlex.quote(str(control_path))}'
    return f'timeout 1 sh -c {shlex.quote(write)}'


def _lua_string(text: str) -> str:
    level = '='
    while f']{level}]' in text:
        level += '='
    return f'[{level}[{text}]{level}]'


class HyprlandCancelKey:
    """Converges Hyprland's binds to `active`; changes run in order off the caller's thread."""

    def __init__(self, key: str, command: str, run=subprocess.run):
        self.key = key.strip()
        self.command = command
        self._run = run
        self._lock = threading.Lock()
        self._want = False
        self._bound = None  # None: not yet checked for a bind left behind
        self._worker = None

    def set_active(self, active: bool) -> None:
        with self._lock:
            self._want = bool(active)
            if self._worker is None and self._bound != self._want:
                self._worker = threading.Thread(target=self._converge, daemon=True)
                self._worker.start()

    def close(self) -> None:
        """Unbind before returning (service shutdown)."""
        self.set_active(False)
        with self._lock:
            worker = self._worker
        if worker is not None:
            worker.join(timeout=HYPRCTL_TIMEOUT * 3)

    def _converge(self):
        # One hyprctl action per pass. A failed bind or unbind is not retried
        # until the state is asked to change again: a user bind on the key, or
        # no Hyprland, will not fix itself mid-recording.
        while True:
            with self._lock:
                want, bound = self._want, self._bound
                if bound == want:
                    self._worker = None
                    return
            failed = False
            if bound is None:
                bound = self._existing_bind() == 'ours'
            elif want:
                bound = self._bind()
                failed = not bound
            else:
                bound = not self._unbind()
                failed = bound
            with self._lock:
                self._bound = bound
                if failed and self._want == want:
                    self._worker = None
                    return

    def _hyprctl(self, *args):
        try:
            result = self._run(['hyprctl', *args], capture_output=True, text=True,
                               timeout=HYPRCTL_TIMEOUT)
        except (OSError, subprocess.SubprocessError) as e:
            log(f'[CANCEL-KEY] hyprctl failed: {e}')
            return None
        return (result.stdout or '').strip()

    def _existing_bind(self):
        """'ours', 'theirs' or None for an unmodified bind on the key in the global submap."""
        reply = self._hyprctl('binds', '-j')
        try:
            binds = json.loads(reply or '[]')
        except ValueError:
            return None
        for bind in binds:
            if (bind.get('submap', '') == '' and bind.get('modmask', 0) == 0
                    and str(bind.get('key', '')).lower() == self.key.lower()):
                return 'ours' if bind.get('description') == DESCRIPTION else 'theirs'
        return None

    def _bind(self) -> bool:
        if self._existing_bind() == 'theirs':
            log(f'[CANCEL-KEY] {self.key} already has a Hyprland bind; leaving it alone')
            return False
        lua = (f'hl.bind({_lua_string(self.key)}, hl.dsp.exec_cmd({_lua_string(self.command)}), '
               f'{{ description = {_lua_string(DESCRIPTION)} }})')
        if self._hyprctl('eval', lua) == 'ok':
            return True
        if self._hyprctl('keyword', 'bindd', f',{self.key},{DESCRIPTION},exec,{self.command}') == 'ok':
            return True
        log(f'[CANCEL-KEY] Hyprland refused a bind for {self.key}')
        return False

    def _unbind(self) -> bool:
        if self._existing_bind() != 'ours':
            return True
        if self._hyprctl('eval', f'hl.unbind({_lua_string(self.key)})') == 'ok':
            return True
        return self._hyprctl('keyword', 'unbind', f',{self.key}') == 'ok'
