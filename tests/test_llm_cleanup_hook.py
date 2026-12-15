"""share/hooks/llm-cleanup: cleaned text alone on stdout, or nothing so hyprwhspr pastes the raw transcript."""
import contextlib
import importlib.machinery
import importlib.util
import io
import socket
import stat
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_llm_cleanup import CLEAN, RAW, FakeServer, ok

HOOK = ROOT / 'share' / 'hooks' / 'llm-cleanup'


def load_hook():
    loader = importlib.machinery.SourceFileLoader('llm_cleanup_hook', str(HOOK))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


hook = load_hook()


def run(stdin, server, *args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = hook.main(['--model', 'fast', *args], stdin=io.StringIO(stdin),
                         connection_factory=server.factory)
    return code, out.getvalue()


class LlmCleanupHookTests(unittest.TestCase):
    def test_stdout_is_only_the_cleaned_text(self):
        # The module logs timing on success: none of it may reach stdout
        self.assertEqual(run(RAW, FakeServer(ok())), (0, CLEAN))

    def test_failure_prints_nothing_and_exits_non_zero(self):
        code, out = run(RAW, FakeServer(socket.timeout('slow')))
        self.assertNotEqual(code, 0)
        self.assertEqual(out, '')

    def test_short_transcript_skips_the_request(self):
        server = FakeServer()
        self.assertEqual(run('yes please', server), (0, ''))
        self.assertEqual(server.requests, [])

    def test_options_reach_the_request(self):
        server = FakeServer(ok())
        with tempfile.TemporaryDirectory() as tmp:
            key_file = Path(tmp) / 'cleanup.key'
            key_file.write_text('sk-file\n')
            run(RAW, server, '--url', 'http://localhost:4000/v1/', '--api-key-file', str(key_file),
                '--temperature', 'default', '--reasoning-effort', 'none')
        _, path, body, headers = server.requests[0]
        self.assertEqual(path, '/v1/chat/completions')
        self.assertEqual(headers['Authorization'], 'Bearer sk-file')
        self.assertNotIn('temperature', body)
        self.assertEqual(body['reasoning_effort'], 'none')

    def test_hook_is_executable(self):
        self.assertTrue(HOOK.stat().st_mode & stat.S_IXUSR)


if __name__ == '__main__':
    unittest.main()
