"""`hyprwhspr config get/set`: schema-checked, single-key, sparse writes."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib" / "src"))

from cli import config  # noqa: E402


class ConfigSetTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.file = self.dir / "config.json"
        patcher = mock.patch.object(config, "USER_CONFIG_DIR", self.dir)
        patcher.start()
        self.addCleanup(patcher.stop)
        # CI sets HYPRWHSPR_ROOT to a missing path; pin the repo's schema.
        schema = mock.patch.object(config, "SCHEMA_FILE", ROOT / "share" / "config.schema.json")
        schema.start()
        self.addCleanup(schema.stop)
        self.addCleanup(self._tmp.cleanup)
        for name in ("log_info", "log_success", "log_error"):
            p = mock.patch.object(config, name)
            setattr(self, name, p.start())
            self.addCleanup(p.stop)

    def write(self, data):
        self.file.write_text(json.dumps(data), encoding="utf-8")

    def read(self):
        return json.loads(self.file.read_text(encoding="utf-8"))

    def test_bare_string_and_json_values(self):
        self.write({"$schema": "x"})
        self.assertTrue(config.set_config_value("language", "en"))
        self.assertTrue(config.set_config_value("primary_shortcut", "SUPER+D"))
        self.assertTrue(config.set_config_value("prefer_clipboard_paste", "true"))
        self.assertEqual(self.read(), {"$schema": "x", "language": "en",
                                       "primary_shortcut": "SUPER+D",
                                       "prefer_clipboard_paste": True})
        self.assertTrue(config.set_config_value("language", "null"))
        self.assertIsNone(self.read()["language"])

    def test_number_like_string_falls_back_to_string(self):
        self.write({})
        self.assertTrue(config.set_config_value("cohere_transcribe_model", "2.0"))
        self.assertEqual(self.read()["cohere_transcribe_model"], "2.0")

    def test_rejects_enum_violation_without_writing(self):
        self.write({"language": "en"})
        self.assertFalse(config.set_config_value("cohere_transcribe_model", "bogus"))
        self.assertEqual(self.read(), {"language": "en"})

    def test_rejects_unknown_key(self):
        self.write({})
        self.assertFalse(config.set_config_value("no_such_key", "1"))
        self.assertFalse(config.set_config_value("$schema", "x"))
        self.assertEqual(self.read(), {})

    def test_prompt_pattern_keys_are_known(self):
        self.write({})
        self.assertTrue(config.set_config_value("whisper_prompt_nl", "Hallo."))
        self.assertEqual(self.read()["whisper_prompt_nl"], "Hallo.")

    def test_sparse_file_keeps_other_keys_and_omits_defaults(self):
        self.write({"$schema": "x", "model": "base", "custom": 1})
        self.assertTrue(config.set_config_value("language", "fr"))
        self.assertEqual(self.read(), {"$schema": "x", "model": "base", "custom": 1,
                                       "language": "fr"})
        self.assertEqual(list(self.dir.iterdir()), [self.file])

    def test_missing_file_is_created_through_config_manager(self):
        def create(verbose=True):
            self.write({"$schema": "x", "transcription_backend": "cohere-transcribe"})

        with mock.patch.object(config, "ConfigManager", side_effect=create) as manager:
            self.assertTrue(config.set_config_value("language", "en"))
        manager.assert_called_once_with(verbose=False)
        self.assertEqual(self.read()["transcription_backend"], "cohere-transcribe")
        self.assertEqual(self.read()["language"], "en")

    def test_model_keys_hint_download(self):
        self.write({})
        config.set_config_value("cohere_transcribe_model", "2.0")
        hints = " ".join(str(c.args[0]) for c in self.log_info.call_args_list)
        self.assertIn("model download", hints)

    def test_get_prints_file_value_then_default(self):
        self.write({"language": "nl"})
        with mock.patch("builtins.print") as out:
            self.assertTrue(config.get_config_value("language"))
            self.assertTrue(config.get_config_value("primary_shortcut"))
            self.assertFalse(config.get_config_value("no_such_key"))
        self.assertEqual([c.args[0] for c in out.call_args_list], ['"nl"', '"SUPER+ALT+D"'])

    def test_get_resolves_legacy_aliases_and_rejects_non_objects(self):
        self.write({"push_to_talk": True})
        with mock.patch("builtins.print") as out:
            self.assertTrue(config.get_config_value("recording_mode"))
        self.assertEqual(out.call_args.args[0], '"push_to_talk"')
        self.write(["not", "an", "object"])
        with mock.patch("builtins.print"):
            self.assertFalse(config.get_config_value("language"))

    def test_command_reports_failure(self):
        self.write({})
        self.assertFalse(config.config_command("set", key="no_such_key", value="1"))
        with mock.patch("builtins.print"):
            self.assertTrue(config.config_command("get", key="language"))


if __name__ == "__main__":
    unittest.main()
