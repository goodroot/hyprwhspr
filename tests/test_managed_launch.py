"""The launcher's light path: plain launches skip managed_install, lifecycle commands do not."""
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'lib/src'))

import managed_install as managed
import managed_launch
from tests.test_managed_install import ManagedFixture

# Stands in for the environment's Python and reports how it was started.
ENV_PYTHON = '''#!/bin/sh
printf 'args:%s\\n' "$*"
printf 'root:%s config:%s backend:%s resolved:%s lock:%s\\n' "$HYPRWHSPR_ROOT" "$XDG_CONFIG_HOME" \\
    "$HYPRWHSPR_BACKEND_ENV" "${HYPRWHSPR_RESOLVED_GENERATION-unset}" "${HYPRWHSPR_INSTALL_LOCK_FD:+held}"
printf 'generation:%s\\n' "$HYPRWHSPR_GENERATION"
'''


class ManagedLaunchTests(ManagedFixture):
    def setUp(self):
        super().setUp()
        self.payload = self.root / 'payload'
        (self.payload / 'lib/src').mkdir(parents=True)
        for name in ('managed_launch.py', 'managed_install.py'):
            shutil.copy(ROOT / 'lib/src' / name, self.payload / 'lib/src' / name)
        self.generation = {'root': str(self.payload), 'xdg': {'config': str(self.root / 'pinned')}}
        for kind in ('cli', 'backend'):
            python = self.root / kind / 'bin/python'
            python.parent.mkdir(parents=True)
            python.write_text(ENV_PYTHON, encoding='utf-8')
            python.chmod(0o755)
            self.generation[kind] = {'path': str(self.root / kind)}
        self.base = self.root / 'xdg-data/hyprwhspr'
        managed.atomic_json(self.base / 'current.json', self.generation)
        (self.base / 'interpreter').write_text(sys.executable + '\n', encoding='utf-8')

    def run_launcher(self, *args):
        return subprocess.run(['bash', str(ROOT / 'scripts/managed-launcher.sh'), *args],
                              capture_output=True, text=True, timeout=30)

    def break_managed_install(self):
        (self.payload / 'lib/src/managed_install.py').write_text(
            'raise RuntimeError("managed_install reached")\n', encoding='utf-8')

    def test_plain_launches_never_load_managed_install(self):
        self.break_managed_install()
        for args, kind, script in (((), 'backend', 'lib/main.py'), (('record', 'start'), 'cli', 'lib/cli.py'),
                                   (('status',), 'cli', 'lib/cli.py'), (('test', '--live'), 'backend', 'lib/cli.py')):
            with self.subTest(args=args):
                result = self.run_launcher(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('args:' + ' '.join(['-s', str(self.payload / script), *args]), result.stdout)
                self.assertIn(f"root:{self.payload} config:{self.root / 'pinned'} "
                              f"backend:{self.root / 'backend'} resolved:unset lock:\n", result.stdout)
                self.assertEqual(json.loads(result.stdout.split('generation:')[1]), self.generation)
        self.assertEqual(list(self.payload.rglob('*.pyc')), [])

    def test_every_lifecycle_command_goes_through_managed_install(self):
        self.break_managed_install()
        for command in managed_launch.MANAGED_COMMANDS:
            with self.subTest(command=command):
                result = self.run_launcher(command)
                self.assertEqual(result.returncode, 1)
                self.assertIn('managed_install reached', result.stderr)

    def test_lifecycle_command_recovers_the_journal_and_holds_the_lock(self):
        journal = self.root / 'xdg-state/hyprwhspr/transaction.json'
        staged = self.base / 'environments/half-built'
        staged.mkdir(parents=True)
        managed.atomic_json(journal, {'phase': 'staging', 'old': None, 'created': [str(staged)]})
        self.assertEqual(self.run_launcher('status').returncode, 0)
        self.assertTrue(journal.exists())  # a plain launch leaves it for the next lifecycle command
        result = self.run_launcher('config', 'show')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('lock:held', result.stdout)
        self.assertFalse(journal.exists())
        self.assertFalse(staged.exists())
        self.assertEqual(list(self.payload.rglob('*.pyc')), [])

    def test_missing_transcription_environment_names_the_fix(self):
        del self.generation['backend']
        managed.atomic_json(self.base / 'current.json', self.generation)
        result = self.run_launcher()
        self.assertEqual(result.returncode, 1)
        self.assertIn('Run hyprwhspr setup', result.stderr)

    def test_both_clean_environments_agree(self):
        with mock.patch.dict(os.environ, {'PYTHONPATH': '/x', 'PIP_TARGET': '/x', 'VIRTUAL_ENV': '/x',
                                         'HYPRWHSPR_INSTALL_LOCK_FD': '9', 'KEPT': 'yes'}):
            self.assertEqual(managed_launch.clean_env(), managed.clean_env())


if __name__ == '__main__':
    unittest.main()
