"""The cancel key is bound in Hyprland only while recording, never over a user's bind."""
import json
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib" / "src"))
sys.path.insert(0, str(ROOT / "lib"))

from hyprland_cancel_key import DESCRIPTION, HyprlandCancelKey, cancel_command


class FakeHyprland:
    """hyprctl over a bind table. lua=True refuses keyword, False refuses eval."""

    def __init__(self, lua=True, binds=None):
        self.lua = lua
        self.binds = list(binds or [])
        self.calls = []

    def run(self, argv, **kwargs):
        self.calls.append(argv[1:])
        command, args = argv[1], argv[2:]
        out = 'ok'
        if command == 'binds':
            out = json.dumps(self.binds)
        elif command == 'eval':
            if not self.lua:
                out = 'unknown request'
            elif args[0].startswith('hl.bind('):
                self.binds.append({'key': 'escape', 'modmask': 0, 'submap': '',
                                   'description': DESCRIPTION})
            elif args[0].startswith('hl.unbind('):
                self.binds = [b for b in self.binds if b['submap'] or b['key'] != 'escape']
        elif command == 'keyword':
            if self.lua:
                out = "keyword can't work with non-legacy parsers. Use eval."
            elif args[0] == 'bindd':
                self.binds.append({'key': 'escape', 'modmask': 0, 'submap': '',
                                   'description': DESCRIPTION})
            elif args[0] == 'unbind':
                self.binds = [b for b in self.binds if b['submap'] or b['key'] != 'escape']
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr='')

    def ours(self):
        return [b for b in self.binds if b.get('description') == DESCRIPTION]


def settle(key):
    with key._lock:
        worker = key._worker
    if worker is not None:
        worker.join(timeout=5)


class HyprlandCancelKeyTests(unittest.TestCase):
    def make(self, hyprland):
        return HyprlandCancelKey('escape', 'cancel-cmd', run=hyprland.run)

    def test_bound_while_recording_and_removed_after(self):
        for lua in (True, False):
            with self.subTest(lua=lua):
                hyprland = FakeHyprland(lua=lua)
                key = self.make(hyprland)
                key.set_active(True)
                settle(key)
                self.assertEqual(len(hyprland.ours()), 1)
                key.set_active(False)
                settle(key)
                self.assertEqual(hyprland.ours(), [])

    def test_repeat_status_write_starts_no_worker(self):
        hyprland = FakeHyprland()
        key = self.make(hyprland)
        key.set_active(False)
        settle(key)
        hyprland.calls.clear()
        key.set_active(False)
        self.assertIsNone(key._worker)
        self.assertEqual(hyprland.calls, [])

    def test_user_bind_on_key_is_never_replaced_or_removed(self):
        user_bind = {'key': 'Escape', 'modmask': 0, 'submap': '', 'description': ''}
        hyprland = FakeHyprland(binds=[user_bind])
        key = self.make(hyprland)
        key.set_active(True)
        settle(key)
        key.set_active(False)
        settle(key)
        self.assertEqual(hyprland.binds, [user_bind])

    def test_submap_bind_on_same_key_survives(self):
        resize = {'key': 'escape', 'modmask': 0, 'submap': 'resize', 'description': ''}
        hyprland = FakeHyprland(binds=[resize])
        key = self.make(hyprland)
        key.set_active(True)
        settle(key)
        key.set_active(False)
        settle(key)
        self.assertEqual(hyprland.binds, [resize])

    def test_bind_left_by_a_crash_is_removed_at_start(self):
        leftover = {'key': 'escape', 'modmask': 0, 'submap': '', 'description': DESCRIPTION}
        hyprland = FakeHyprland(binds=[leftover])
        key = self.make(hyprland)
        key.set_active(False)
        settle(key)
        self.assertEqual(hyprland.binds, [])

    def test_close_unbinds_before_returning(self):
        hyprland = FakeHyprland()
        key = self.make(hyprland)
        key.set_active(True)
        settle(key)
        key.close()
        self.assertEqual(hyprland.ours(), [])

    def test_quick_start_stop_ends_unbound(self):
        hyprland = FakeHyprland()
        key = self.make(hyprland)
        for _ in range(5):
            key.set_active(True)
            key.set_active(False)
        settle(key)
        self.assertEqual(hyprland.ours(), [])

    def test_no_hyprctl_gives_up_without_spinning(self):
        def missing(argv, **kwargs):
            raise FileNotFoundError('hyprctl')
        key = HyprlandCancelKey('escape', 'cancel-cmd', run=missing)
        key.set_active(True)
        settle(key)
        with key._lock:
            self.assertIsNone(key._worker)


class CancelCommandTests(unittest.TestCase):
    def test_writes_cancel_to_the_fifo_with_a_timeout(self):
        cmd = cancel_command('/run/user/1000/hyprwhspr/recording_control')
        self.assertTrue(cmd.startswith('timeout 1 sh -c '))
        self.assertIn("echo cancel > /run/user/1000/hyprwhspr/recording_control", cmd)


class RecordingStatusDrivesKeyTests(unittest.TestCase):
    """Every path that ends a recording writes the status, so the key follows it."""

    def test_status_write_sets_key_state(self):
        import tempfile
        from unittest import mock
        import app.feedback as feedback

        calls = []
        fake_self = mock.Mock()
        fake_self._hyprland_cancel_key.set_active = calls.append
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(feedback, 'RECORDING_STATUS_FILE', Path(tmp) / 'recording_status'):
            feedback.FeedbackMixin._write_recording_status(fake_self, True)
            feedback.FeedbackMixin._write_recording_status(fake_self, False)
        self.assertEqual(calls, [True, False])


if __name__ == '__main__':
    unittest.main()
