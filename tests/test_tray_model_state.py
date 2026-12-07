"""The tray script's model states, run against stub system tools in a temp runtime."""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAY = ROOT / 'config' / 'hyprland' / 'hyprwhspr-tray.sh'
STUBS = {
    'systemctl': '#!/bin/sh\nexit 0\n',
    'pactl': '#!/bin/sh\ncase "$*" in\n'
             '  *sources*) printf "1\\talsa_input.mic\\tmodule\\ts16le\\tIDLE\\n";;\n'
             '  *default-source*) echo alsa_input.mic;;\nesac\n',
}


@unittest.skipUnless(shutil.which('bash'), 'bash required')
class TrayModelStateTests(unittest.TestCase):
    def _status(self, *markers):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'bin').mkdir()
            for name, body in STUBS.items():
                stub = root / 'bin' / name
                stub.write_text(body)
                stub.chmod(0o755)
            runtime = root / 'run' / 'hyprwhspr'
            runtime.mkdir(parents=True)
            for marker in markers:
                (runtime / marker).write_text('Run: hyprwhspr setup to update.')
            env = {'HOME': tmp, 'PATH': f"{root / 'bin'}:/usr/bin:/bin",
                   'XDG_RUNTIME_DIR': str(root / 'run'), 'XDG_CONFIG_HOME': str(root / 'cfg')}
            for _ in range(2):  # the first reading of a new state is debounced
                out = subprocess.run(['bash', str(TRAY), 'status'], env=env, capture_output=True,
                                     text=True, timeout=30).stdout
        return json.loads(out)

    def test_failed_load_outranks_an_earlier_unload(self):
        state = self._status('model_unloaded', 'model_failed')
        self.assertEqual(state['class'], 'error')
        self.assertIn('Model failed to load', state['tooltip'])
        self.assertIn('Run: hyprwhspr setup to update.', state['tooltip'])

    def test_unload_alone_still_reads_unloaded(self):
        state = self._status('model_unloaded')
        self.assertNotEqual(state['class'], 'error')
        self.assertIn('nload', state['tooltip'])


if __name__ == '__main__':
    unittest.main()
