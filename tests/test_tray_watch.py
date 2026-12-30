"""The tray script's watch mode: one line per change, few processes, no leftovers."""
import json
import os
import select
import shutil
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAY = ROOT / 'config' / 'hyprland' / 'hyprwhspr-tray.sh'
STUBS = {
    'systemctl': '#!/bin/sh\nprintf "systemctl %s\\n" "$*" >> "$CALLS"\n'
                 'pid=$(cat "$HOME/service.pid")\n'
                 'case "$*" in\n'
                 '  *MainPID*) echo "${pid:-0}";;\n'
                 '  *is-active*) [ -n "$pid" ];;\n'
                 '  *) exit 1;;\nesac\n',
    'pactl': '#!/bin/sh\nprintf "pactl\\n" >> "$CALLS"\ncase "$*" in\n'
             '  *sources*) printf "1\\talsa_input.mic\\tmodule\\ts16le\\tIDLE\\n";;\n'
             '  *default-source*) echo alsa_input.mic;;\nesac\n',
}


@unittest.skipUnless(shutil.which('bash') and Path('/proc/self').exists(), 'bash and /proc required')
class TrayWatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'bin').mkdir()
        for name, body in STUBS.items():
            stub = self.root / 'bin' / name
            stub.write_text(body)
            stub.chmod(0o755)
        self.runtime = self.root / 'run/hyprwhspr'
        self.runtime.mkdir(parents=True)
        self.data = self.root / '.local/share/hyprwhspr'
        self.data.mkdir(parents=True)
        (self.data / 'current.json').write_text('{"backend": "old"}')
        self.calls = self.root / 'calls'
        self.calls.touch()
        self.service = subprocess.Popen(['sleep', '60'])
        self.addCleanup(self.stop_service)
        (self.root / 'service.pid').write_text(str(self.service.pid))
        # A copy: a test can remove it the way an update does, and the sound
        # devices it looks for need not exist on the machine running the tests.
        self.script = self.root / 'release/config/hyprland/hyprwhspr-tray.sh'
        self.script.parent.mkdir(parents=True)
        source = TRAY.read_text(encoding='utf-8')
        self.assertIn('/dev/snd', source)
        self.script.write_text(source.replace('/dev/snd', str(self.root)), encoding='utf-8')

    def stop_service(self):
        (self.root / 'service.pid').write_text('')
        self.service.kill()
        self.service.wait()

    def watch(self):
        env = {'HOME': str(self.root), 'PATH': f"{self.root / 'bin'}:/usr/bin:/bin", 'CALLS': str(self.calls),
               'XDG_RUNTIME_DIR': str(self.root / 'run'), 'XDG_CONFIG_HOME': str(self.root / 'cfg')}
        # SIGPIPE ignored, as it reaches the script through the Python launcher.
        process = subprocess.Popen(['bash', str(self.script), 'watch'], env=env, stdout=subprocess.PIPE,
                                   restore_signals=False, start_new_session=True,
                                   preexec_fn=lambda: signal.signal(signal.SIGPIPE, signal.SIG_IGN))

        def end():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            process.stdout.close()
        self.addCleanup(end)
        return process

    def line(self, process, timeout=8):
        """The next line, or None if the watcher stays quiet."""
        if not select.select([process.stdout], [], [], timeout)[0]:
            return None
        return json.loads(os.read(process.stdout.fileno(), 65536).decode().splitlines()[-1])

    def test_prints_changes_only_and_rarely_starts_a_process(self):
        process = self.watch()
        self.assertEqual(self.line(process)['class'], 'ready')
        time.sleep(1.5)  # past the settling read
        self.calls.write_text('')
        self.assertIsNone(self.line(process, timeout=3))
        self.assertLessEqual(len(self.calls.read_text().splitlines()), 4)  # at most one full reading

        (self.runtime / 'model_unloaded').touch()
        self.assertEqual(self.line(process, timeout=3)['class'], 'unloaded')
        (self.runtime / 'model_unloaded').unlink()
        self.assertEqual(self.line(process, timeout=3)['class'], 'ready')

        (self.runtime / 'audio_level').write_text('0.2')
        (self.runtime / 'recording_status').write_text('true')
        self.assertEqual(self.line(process, timeout=3)['class'], 'recording')
        (self.runtime / 'recording_status').unlink()
        self.assertEqual(self.line(process, timeout=3)['class'], 'ready')

    def test_notices_the_service_stop_and_start(self):
        process = self.watch()
        self.assertEqual(self.line(process)['class'], 'ready')
        self.stop_service()
        self.assertEqual(self.line(process, timeout=4)['class'], 'stopped')
        self.service = subprocess.Popen(['sleep', '60'])
        (self.root / 'service.pid').write_text(str(self.service.pid))
        self.assertEqual(self.line(process, timeout=4)['class'], 'ready')

    def test_a_recording_with_a_slow_microphone_shows_once_it_starts(self):
        status = self.runtime / 'recording_status'
        status.write_text('true')
        old = time.time() - 5
        os.utime(status, (old, old))  # begun a while ago, no level from the mic yet
        process = self.watch()
        self.assertEqual(self.line(process)['class'], 'ready')
        time.sleep(1.5)  # past the settling read
        (self.runtime / 'audio_level').write_text('0.2')
        self.assertEqual(self.line(process, timeout=2)['class'], 'recording')

    def test_never_schedules_by_the_wall_clock(self):
        watch = TRAY.read_text(encoding='utf-8').split('read_signals() {')[1].split('# Main menu')[0]
        code = '\n'.join(line for line in watch.splitlines() if not line.lstrip().startswith('#'))
        self.assertNotIn('SECONDS', code)

    def test_an_error_is_still_debounced(self):
        process = self.watch()
        self.assertEqual(self.line(process)['class'], 'ready')
        (self.runtime / 'model_failed').write_text('no model')
        state = self.line(process, timeout=5)
        self.assertEqual(state['class'], 'error')
        self.assertIn('no model', state['tooltip'])

    def test_ends_with_its_bar_and_with_its_release(self):
        process = self.watch()
        self.assertEqual(self.line(process)['class'], 'ready')
        process.stdout.close()  # the bar is gone: the next line has no reader
        (self.runtime / 'model_unloaded').touch()
        self.assertEqual(process.wait(timeout=5), 0)

        process = self.watch()
        self.assertIsNotNone(self.line(process))
        (self.data / 'current.json').write_text('{"backend": "new"}')  # setup chose another backend
        self.assertEqual(process.wait(timeout=8), 0)

        process = self.watch()
        self.assertIsNotNone(self.line(process))
        self.script.unlink()  # an update removed this release
        self.assertEqual(process.wait(timeout=5), 0)


if __name__ == '__main__':
    unittest.main()
