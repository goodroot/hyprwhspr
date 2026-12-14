"""llm_cleanup: a kept-open connection, and the raw transcript on every failure."""
import http.client
import json
import socket
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib" / "src"))
sys.path.insert(0, str(ROOT / "lib"))

import llm_cleanup
from llm_cleanup import LlmCleaner, cleaner_from_settings


RAW = 'um so I think we should uh meet at three no wait at four tomorrow'
CLEAN = 'I think we should meet at four tomorrow.'


class FakeServer:
    """Scripted replies; each is (status, content, finish_reason) or an exception to raise."""

    def __init__(self, *replies, will_close=False):
        self.replies = list(replies)
        self.connects = 0
        self.requests = []
        self.will_close = will_close

    def factory(self, scheme, host, port, timeout):
        self.opened = (scheme, host, port)
        return FakeConnection(self)


class FakeResponse:
    def __init__(self, status, payload, will_close):
        self.status = status
        self._payload = payload
        self.will_close = will_close

    def read(self):
        return self._payload


class FakeConnection:
    def __init__(self, server):
        self.server = server
        self.sock = mock.Mock()
        self.closed = False

    def connect(self):
        self.server.connects += 1

    def request(self, method, path, body, headers):
        self.server.requests.append((method, path, json.loads(body), headers))

    def getresponse(self):
        reply = self.server.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        status, content, finish = reply
        payload = json.dumps({'choices': [{'message': {'content': content},
                                           'finish_reason': finish}]}).encode()
        return FakeResponse(status, payload, self.server.will_close)

    def close(self):
        self.closed = True


def ok(content=CLEAN):
    return (200, content, 'stop')


def cleaner(server, **options):
    return LlmCleaner('https://llm.example/v1', 'fast', api_key='sk-test',
                      connection_factory=server.factory, **options)


class LlmCleanerTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(llm_cleanup, 'log')
        self.log = patcher.start()
        self.addCleanup(patcher.stop)

    def test_cleans_over_one_kept_open_connection(self):
        server = FakeServer(ok(), ok())
        c = cleaner(server)
        self.assertEqual(c.clean(RAW), CLEAN)
        self.assertEqual(c.clean(RAW), CLEAN)
        self.assertEqual(server.connects, 1)
        method, path, body, headers = server.requests[0]
        self.assertEqual((method, path), ('POST', '/v1/chat/completions'))
        self.assertEqual(server.opened, ('https', 'llm.example', None))
        self.assertEqual(headers['Authorization'], 'Bearer sk-test')
        self.assertIn(RAW, body['messages'][-1]['content'])

    def test_warm_connects_before_the_text_exists(self):
        server = FakeServer(ok())
        c = cleaner(server)
        c.warm()
        for thread in threading.enumerate():
            if thread is not threading.current_thread() and thread.daemon:
                thread.join(timeout=2)
        self.assertEqual(server.connects, 1)
        c.clean(RAW)
        self.assertEqual(server.connects, 1)

    def test_connection_the_server_dropped_is_reopened_once(self):
        server = FakeServer(ok(), http.client.RemoteDisconnected('closed'), ok())
        c = cleaner(server)
        c.clean(RAW)
        self.assertEqual(c.clean(RAW), CLEAN)
        self.assertEqual(server.connects, 2)

    def test_fresh_connection_failing_is_not_retried(self):
        server = FakeServer(http.client.RemoteDisconnected('closed'), ok())
        self.assertIsNone(cleaner(server).clean(RAW))
        self.assertEqual(len(server.requests), 1)

    def test_timeout_keeps_the_transcript(self):
        self.assertIsNone(cleaner(FakeServer(socket.timeout('slow'))).clean(RAW))

    def test_cut_off_reply_keeps_the_transcript(self):
        self.assertIsNone(cleaner(FakeServer((200, 'I think we', 'length'))).clean(RAW))

    def test_http_error_keeps_the_transcript(self):
        self.assertIsNone(cleaner(FakeServer((400, '', 'stop'))).clean(RAW))

    def test_answer_instead_of_cleanup_keeps_the_transcript(self):
        self.assertIsNone(cleaner(FakeServer(ok('Sure! Here are some tips. ' * 10))).clean(RAW))

    def test_short_dictation_sends_nothing(self):
        server = FakeServer()
        self.assertIsNone(cleaner(server).clean('yes please'))
        self.assertEqual((server.connects, server.requests), (0, []))

    def test_server_closing_after_reply_forces_a_new_connection(self):
        server = FakeServer(ok(), ok(), will_close=True)
        c = cleaner(server)
        c.clean(RAW)
        c.clean(RAW)
        self.assertEqual(server.connects, 2)

    def test_temperature_and_reasoning_options(self):
        server = FakeServer(ok(), ok())
        cleaner(server).clean(RAW)
        cleaner(server, temperature=None, reasoning_effort='none').clean(RAW)
        first, second = (body for _, _, body, _ in server.requests)
        self.assertEqual(first['temperature'], 0.0)
        self.assertNotIn('reasoning_effort', first)
        self.assertNotIn('temperature', second)
        self.assertEqual(second['reasoning_effort'], 'none')


class SettingsTests(unittest.TestCase):
    def test_off_without_url_and_model(self):
        self.assertIsNone(cleaner_from_settings(lambda key, default=None: default))

    def test_reads_key_file_and_options(self):
        import tempfile
        with tempfile.NamedTemporaryFile('w', suffix='.key') as key:
            key.write('sk-file\n')
            key.flush()
            settings = {
                'llm_cleanup_url': 'http://localhost:4000/v1',
                'llm_cleanup_model': 'fast',
                'llm_cleanup_api_key_file': key.name,
                'llm_cleanup_timeout': 1.5,
                'llm_cleanup_temperature': None,
                'llm_cleanup_reasoning_effort': 'none',
            }
            c = cleaner_from_settings(lambda k, d=None: settings.get(k, d))
        self.assertEqual((c.timeout, c.temperature, c.reasoning_effort), (1.5, None, 'none'))
        self.assertEqual(c._headers['Authorization'], 'Bearer sk-file')


class InjectorTests(unittest.TestCase):
    """The injector cleans after preprocessing and before the user's hook."""

    def make_injector(self, settings):
        from text_injector import TextInjector
        injector = TextInjector.__new__(TextInjector)
        injector.config_manager = mock.Mock()
        injector.config_manager.get_setting.side_effect = lambda k, d=None: settings.get(k, d)
        return injector

    def test_off_by_default(self):
        injector = self.make_injector({})
        self.assertEqual(injector._clean_with_llm(RAW), RAW)

    def test_cleaned_text_replaces_transcript_and_failure_keeps_it(self):
        injector = self.make_injector({'llm_cleanup_url': 'http://x/v1', 'llm_cleanup_model': 'm'})
        with mock.patch('text_injector.cleaner_from_settings') as build:
            build.return_value.clean.side_effect = [CLEAN, None]
            self.assertEqual(injector._clean_with_llm(RAW), CLEAN)
            self.assertEqual(injector._clean_with_llm(RAW), RAW)
            injector.warm_llm_cleanup()
            build.return_value.warm.assert_called_once()
            self.assertEqual(build.call_count, 1)  # settings unchanged: one cleaner

    def test_runs_before_the_post_transcription_hook(self):
        injector = self.make_injector({})
        order = []
        injector._preprocess_text = lambda text, context=None: text
        injector._clean_with_llm = lambda text: order.append('clean') or CLEAN
        def hook(text):
            order.append(('hook', text))
            raise RuntimeError('stop here')
        injector._run_post_transcription_hook = hook
        with self.assertRaises(RuntimeError):
            injector._prepare_and_inject_text(RAW)
        self.assertEqual(order, ['clean', ('hook', CLEAN)])


if __name__ == '__main__':
    unittest.main()
