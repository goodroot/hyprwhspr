import importlib
import contextlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from tests.evdev_stub import modifier_codes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib" / "src"))


def _stub_if_missing(name, **attrs):
    """Install a stub module only if the real one cannot be imported.

    The cli modules transitively import global_shortcuts -> evdev (a hard import)
    and rich (prompt/console/table). On a dev machine these are installed and we
    must NOT shadow them; in a bare CI we fall back to a minimal stub so the
    import still works.
    """
    try:
        importlib.import_module(name)
    except Exception:
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module


_stub_if_missing("rich")
_stub_if_missing("rich.prompt", Prompt=object, Confirm=object)
_stub_if_missing("rich.console", Console=object)
_stub_if_missing("rich.table", Table=object)
_stub_if_missing(
    "evdev",
    InputDevice=object,
    list_devices=lambda: [],
    categorize=lambda *a, **k: None,
    ecodes=modifier_codes(),
    UInput=object,
)

from cli import config, install, setup, systemd, uninstall  # noqa: E402
from config_manager import ConfigManager  # noqa: E402


def _unredirected_path_globals(module, redirected):
    """Module-level filesystem paths a sandboxed run would still act on."""
    return sorted(
        name
        for name, value in vars(module).items()
        if name.isupper() and isinstance(value, Path) and name not in redirected
    )


class SetupCommandScopeTests(unittest.TestCase):
    def test_sway_focus_diagnostic_names_the_cause(self):
        for reason, cause in (('no-view', 'Focus a window'), ('ipc', 'Check SWAYSOCK'),
                              ('seats', 'exactly one seat')):
            with self.subTest(reason=reason), \
                    mock.patch.dict(config.os.environ, {'XDG_CURRENT_DESKTOP': 'sway'}, clear=True), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                config._explain_undetected_window(reason)
            self.assertIn('Nothing will paste', output.getvalue())
            self.assertIn(cause, output.getvalue())
            self.assertNotIn('falls back to Ctrl+V', output.getvalue())


    def test_service_setup_imports_sway_socket(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                mock.patch.dict(systemd.os.environ, {}, clear=True),
                mock.patch.object(systemd, 'HYPRWHSPR_ROOT', str(ROOT)),
                mock.patch.object(systemd, 'USER_SYSTEMD_DIR', Path(directory)),
                mock.patch.object(systemd, '_validate_hyprwhspr_root', return_value=True),
                mock.patch.object(systemd, 'is_nix_install', return_value=False),
                mock.patch.object(systemd, '_migrate_remove_managed_ydotool_unit'),
                mock.patch.object(systemd, 'run_command', return_value=mock.Mock(returncode=0)) as run,
                mock.patch.object(systemd.subprocess, 'run', return_value=mock.Mock(returncode=1)),
            ):
                self.assertTrue(systemd.setup_systemd('install'))
            imports = [call.args[0] for call in run.call_args_list
                       if call.args[0][:3] == ['systemctl', '--user', 'import-environment']]
            self.assertEqual(len(imports), 1)
            self.assertTrue({'SWAYSOCK', 'NIRI_SOCKET', 'HYPRLAND_INSTANCE_SIGNATURE',
                             'WAYLAND_DISPLAY', 'DISPLAY', 'XAUTHORITY', 'XDG_SESSION_TYPE',
                             'XDG_CURRENT_DESKTOP', 'XDG_SESSION_DESKTOP', 'DESKTOP_SESSION'}
                            .issubset(imports[0][3:]))

    def test_run_command_is_not_function_local(self):
        # Regression: a conditional local re-import of run_command made it a
        # function-local throughout setup_command, so non-cloud GNOME setups hit
        # UnboundLocalError at the gsettings (toolkit-accessibility) call. It must
        # resolve to the module-level helper instead.
        self.assertNotIn(
            "run_command", setup.setup_command.__code__.co_varnames
        )

    def test_gnome_detection_uses_session_desktop_fallback(self):
        with mock.patch.dict(
            setup.os.environ,
            {
                "XDG_CURRENT_DESKTOP": "",
                "XDG_SESSION_DESKTOP": "gnome",
                "DESKTOP_SESSION": "",
            },
            clear=True,
        ):
            self.assertTrue(setup._is_gnome_or_mutter_session())

    def test_kde_detection_uses_session_desktop_fallback(self):
        for env in (
            {"XDG_CURRENT_DESKTOP": "KDE"},
            {"XDG_SESSION_DESKTOP": "plasma"},
            {"DESKTOP_SESSION": "plasmawayland"},
            {"XDG_CURRENT_DESKTOP": "KDE:plasma"},
        ):
            with self.subTest(env=env):
                with mock.patch.dict(setup.os.environ, env, clear=True):
                    self.assertTrue(setup._is_kde_plasma_session())
                    self.assertFalse(setup._is_gnome_or_mutter_session())

    def test_non_kde_desktops_are_not_mistaken_for_plasma(self):
        for env in (
            {"XDG_CURRENT_DESKTOP": "niri"},
            {"XDG_CURRENT_DESKTOP": "Hyprland"},
            {"XDG_CURRENT_DESKTOP": "GNOME"},
            {},
        ):
            with self.subTest(env=env):
                with mock.patch.dict(setup.os.environ, env, clear=True):
                    self.assertFalse(setup._is_kde_plasma_session())

    def test_accessibility_bridge_offer_is_not_function_local(self):
        # Same class of regression as run_command above: the a11y prompt moved out
        # of the GNOME/Mutter arm into its own step, so it must still resolve to
        # the module-level helper rather than a function-local rebinding.
        self.assertNotIn(
            "_offer_accessibility_bridge", setup.setup_command.__code__.co_varnames
        )
        self.assertTrue(callable(setup._offer_accessibility_bridge))

    def test_kde_uses_busctl_even_when_gsettings_is_installed(self):
        # gsettings is commonly present on KDE (GTK apps pull glib in) but the
        # org.gnome.desktop.interface schema need not be, and it isn't what the
        # Plasma session reads. The org.a11y.Status property must be written
        # directly regardless of gsettings being on PATH.
        calls = []

        def fake_run_command(cmd, **kwargs):
            calls.append(cmd)
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        class AcceptDefaultConfirm:
            @staticmethod
            def ask(*_args, **_kwargs):
                return True

        with (
            mock.patch.object(setup, "Confirm", AcceptDefaultConfirm),
            mock.patch.object(setup, "_accessibility_bridge_enabled", return_value=False),
            mock.patch.object(setup, "_check_atspi_availability", return_value=True),
            mock.patch.object(setup.shutil, "which", return_value="/usr/bin/anything"),
            mock.patch.object(setup, "run_command", side_effect=fake_run_command),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            enabled = setup._offer_accessibility_bridge("KDE Plasma", desktop_is_gnome=False)

        self.assertTrue(enabled)
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            calls[0],
            ["busctl", "--user", "set-property", "org.a11y.Bus", "/org/a11y/bus",
             "org.a11y.Status", "IsEnabled", "b", "true"],
        )

    def test_gnome_falls_back_to_busctl_without_gsettings(self):
        calls = []

        def fake_run_command(cmd, **kwargs):
            calls.append(cmd)
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        class AcceptDefaultConfirm:
            @staticmethod
            def ask(*_args, **_kwargs):
                return True

        def fake_which(name):
            return None if name == "gsettings" else f"/usr/bin/{name}"

        with (
            mock.patch.object(setup, "Confirm", AcceptDefaultConfirm),
            mock.patch.object(setup, "_accessibility_bridge_enabled", return_value=False),
            mock.patch.object(setup, "_check_atspi_availability", return_value=True),
            mock.patch.object(setup.shutil, "which", side_effect=fake_which),
            mock.patch.object(setup, "run_command", side_effect=fake_run_command),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            setup._offer_accessibility_bridge("GNOME", desktop_is_gnome=True)

        self.assertEqual(calls[0][0], "busctl")

    def test_kde_x11_does_not_need_the_accessibility_bridge(self):
        # X11 windows resolve through xdotool, so the bridge buys Plasma nothing
        # there — but the session is still recognised as KDE.
        with mock.patch.dict(
            setup.os.environ,
            {"XDG_CURRENT_DESKTOP": "KDE", "XDG_SESSION_TYPE": "x11"},
            clear=True,
        ):
            self.assertTrue(setup._is_kde_plasma_session())
            self.assertTrue(setup._is_x11_session())

        with mock.patch.dict(
            setup.os.environ,
            {"XDG_CURRENT_DESKTOP": "KDE", "XDG_SESSION_TYPE": "wayland"},
            clear=True,
        ):
            self.assertTrue(setup._is_kde_plasma_session())
            self.assertFalse(setup._is_x11_session())

    def test_accessibility_bridge_prefers_gsettings_when_available(self):
        calls = []

        def fake_run_command(cmd, **kwargs):
            calls.append(cmd)
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        class AcceptDefaultConfirm:
            @staticmethod
            def ask(*_args, **_kwargs):
                return True

        with (
            mock.patch.object(setup, "Confirm", AcceptDefaultConfirm),
            mock.patch.object(setup, "_accessibility_bridge_enabled", return_value=False),
            mock.patch.object(setup, "_check_atspi_availability", return_value=True),
            mock.patch.object(setup.shutil, "which", return_value="/usr/bin/gsettings"),
            mock.patch.object(setup, "run_command", side_effect=fake_run_command),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            setup._offer_accessibility_bridge("GNOME", desktop_is_gnome=True)

        self.assertEqual(
            calls,
            [["gsettings", "set", "org.gnome.desktop.interface",
              "toolkit-accessibility", "true"]],
        )

    def test_accessibility_bridge_skips_prompt_without_atspi_bindings(self):
        def refuse(*_args, **_kwargs):
            raise AssertionError("must not prompt when the bindings are missing")

        output = io.StringIO()
        with (
            mock.patch.object(setup, "Confirm", types.SimpleNamespace(ask=refuse)),
            mock.patch.object(setup, "_accessibility_bridge_enabled", return_value=False),
            mock.patch.object(setup, "_check_atspi_availability", return_value=False),
            mock.patch.object(setup, "run_command", side_effect=refuse),
            contextlib.redirect_stdout(output),
        ):
            enabled = setup._offer_accessibility_bridge("KDE Plasma", desktop_is_gnome=False)

        self.assertFalse(enabled)
        self.assertIn("AT-SPI Python bindings not found", output.getvalue())

    def test_declining_the_bridge_reports_it_as_not_enabled(self):
        # The caller uses this to decide whether to still print the paste_mode
        # fallback advice, which is all a declining user has left.
        class DeclineConfirm:
            @staticmethod
            def ask(*_args, **_kwargs):
                return False

        with (
            mock.patch.object(setup, "Confirm", DeclineConfirm),
            mock.patch.object(setup, "_accessibility_bridge_enabled", return_value=False),
            mock.patch.object(setup, "_check_atspi_availability", return_value=True),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertFalse(
                setup._offer_accessibility_bridge("KDE Plasma", desktop_is_gnome=False)
            )

    def test_failed_enable_reports_it_as_not_enabled(self):
        class AcceptDefaultConfirm:
            @staticmethod
            def ask(*_args, **_kwargs):
                return True

        with (
            mock.patch.object(setup, "Confirm", AcceptDefaultConfirm),
            mock.patch.object(setup, "_accessibility_bridge_enabled", return_value=False),
            mock.patch.object(setup, "_check_atspi_availability", return_value=True),
            mock.patch.object(setup.shutil, "which", return_value="/usr/bin/busctl"),
            mock.patch.object(
                setup, "run_command",
                return_value=types.SimpleNamespace(returncode=1, stdout="", stderr=""),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertFalse(
                setup._offer_accessibility_bridge("KDE Plasma", desktop_is_gnome=False)
            )

    def test_already_enabled_bridge_still_requires_the_bindings(self):
        # The property being true says nothing about `import gi` succeeding; the
        # runtime probe still fails, so this must not report a working route.
        output = io.StringIO()
        with (
            mock.patch.object(setup, "_accessibility_bridge_enabled", return_value=True),
            mock.patch.object(setup, "_check_atspi_availability", return_value=False),
            mock.patch.object(setup, "Confirm", types.SimpleNamespace(
                ask=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no prompt")))),
            contextlib.redirect_stdout(output),
        ):
            self.assertFalse(
                setup._offer_accessibility_bridge("KDE Plasma", desktop_is_gnome=False)
            )

        self.assertIn("AT-SPI Python bindings not found", output.getvalue())

    def test_already_enabled_bridge_is_reported_without_prompting(self):
        # Re-running setup on a configured machine must not warn that window
        # detection is unavailable just because the user declines a prompt that
        # has nothing left to do.
        def refuse(*_args, **_kwargs):
            raise AssertionError("must not prompt when the bridge is already on")

        output = io.StringIO()
        with (
            mock.patch.object(setup, "_accessibility_bridge_enabled", return_value=True),
            mock.patch.object(setup, "_check_atspi_availability", return_value=True),
            mock.patch.object(setup, "Confirm", types.SimpleNamespace(ask=refuse)),
            mock.patch.object(setup, "run_command", side_effect=refuse),
            contextlib.redirect_stdout(output),
        ):
            self.assertTrue(
                setup._offer_accessibility_bridge("KDE Plasma", desktop_is_gnome=False)
            )

        self.assertIn("already enabled", output.getvalue())

    def test_openai_transcription_models_use_recommended_setup_order(self):
        class SelectFirstPrompt:
            @staticmethod
            def ask(*_args, **_kwargs):
                return "1"

        class AcceptDefaultConfirm:
            @staticmethod
            def ask(*_args, **_kwargs):
                return True

        output = io.StringIO()
        with (
            mock.patch.object(setup, "Prompt", SelectFirstPrompt),
            mock.patch.object(setup, "Confirm", AcceptDefaultConfirm),
            mock.patch.object(setup, "get_credential", return_value="sk-existing-key"),
            mock.patch.object(setup, "save_credential", return_value=True),
            contextlib.redirect_stdout(output),
        ):
            selection = setup._prompt_realtime_provider_model_selection()

        self.assertEqual(
            selection,
            ("openai", "gpt-transcribe", "sk-existing-key", None),
        )
        catalog = output.getvalue()
        transcribe_position = catalog.index("OpenAI: GPT Transcribe")
        live_position = catalog.index("OpenAI: GPT Live Transcribe")
        whisper_position = catalog.index("OpenAI: GPT Realtime Whisper")
        self.assertLess(transcribe_position, live_position)
        self.assertLess(live_position, whisper_position)


class RealtimeSetupCatalogTests(unittest.TestCase):
    def _catalog(self):
        class SelectFirstPrompt:
            @staticmethod
            def ask(*_args, **_kwargs):
                return "1"

        class AcceptDefaultConfirm:
            @staticmethod
            def ask(*_args, **_kwargs):
                return True

        output = io.StringIO()
        with (
            mock.patch.object(setup, "Prompt", SelectFirstPrompt),
            mock.patch.object(setup, "Confirm", AcceptDefaultConfirm),
            mock.patch.object(setup, "get_credential", return_value="sk-existing-key"),
            mock.patch.object(setup, "save_credential", return_value=True),
            contextlib.redirect_stdout(output),
        ):
            setup._prompt_realtime_provider_model_selection()
        return output.getvalue()

    def test_transcription_models_are_listed_before_conversational_ones(self):
        catalog = self._catalog()
        last_transcription = catalog.index("OpenAI: GPT Realtime Whisper")
        first_converse = catalog.index("OpenAI: GPT-Realtime-2.1")
        self.assertLess(last_transcription, first_converse)

    def test_rest_only_models_stay_out_of_the_realtime_catalog(self):
        catalog = self._catalog()
        self.assertNotIn("Whisper 1", catalog)
        self.assertNotIn("GPT-4o Transcribe", catalog)

    def test_selecting_a_conversational_model_configures_converse_mode(self):
        self.assertEqual(
            setup.get_realtime_mode("openai", "gpt-realtime-2.1"), "converse"
        )
        self.assertEqual(
            setup.get_realtime_mode("openai", "gpt-transcribe"), "transcribe"
        )


class RemoteConfigSwitchTests(unittest.TestCase):
    """setup_config merges into the existing config, so a switch must
    overwrite every remote key an earlier setup may have left behind."""

    def _switch(self, stale, *args, **kwargs):
        config = dict(stale)
        config.update(setup._generate_remote_config(*args, **kwargs))
        return config

    def test_realtime_switch_clears_a_custom_websocket_url(self):
        stale = {'websocket_url': 'ws://old.example/v1/realtime'}
        config = self._switch(stale, 'openai', 'gpt-transcribe', 'sk', backend_type='realtime-ws')
        self.assertIsNone(config['websocket_url'])

    def test_realtime_custom_keeps_its_websocket_url(self):
        url = 'ws://127.0.0.1:8080/v1/realtime'
        config = self._switch({}, 'custom', 'model', None, {'websocket_url': url}, backend_type='realtime-ws')
        self.assertEqual(config['websocket_url'], url)

    def test_realtime_switch_turns_live_typing_off(self):
        config = self._switch({'realtime_live_typing': True}, 'openai', 'gpt-transcribe', 'sk',
                              backend_type='realtime-ws')
        self.assertFalse(config['realtime_live_typing'])

    def test_realtime_switch_clears_self_hosted_options(self):
        stale = {'websocket_protocol': 'phonon', 'websocket_session_format': 'flat',
                 'websocket_sample_rate': 16000, 'websocket_live_text': 'append_only'}
        config = self._switch(stale, 'openai', 'gpt-transcribe', 'sk', backend_type='realtime-ws')
        for key in stale:
            self.assertIsNone(config[key], key)

    def test_per_recording_provider_warns_about_long_recording_modes(self):
        cases = (
            ('deepgram', None, 'long_form', "Deepgram can't run long_form"),
            ('custom', {'websocket_protocol': 'phonon'}, 'continuous', "phonon can't run continuous"),
            ('deepgram', None, 'toggle', None),
            ('openai', None, 'continuous', None),
        )
        for provider_id, custom_config, mode, expected in cases:
            with self.subTest(provider=provider_id, mode=mode), \
                    mock.patch.object(setup, "log_warning") as warn:
                setup._warn_recording_mode_conflict(provider_id, custom_config, mode)
                if expected:
                    self.assertIn(expected, warn.call_args.args[0])
                else:
                    warn.assert_not_called()

    def test_realtime_nemo_preset_fills_the_server_shape(self):
        class Answers:
            @staticmethod
            def ask(_prompt, choices=None, default=None, **_kwargs):
                answer = next(answers)
                return answer or default

        class Confirms:
            @staticmethod
            def ask(prompt, default=None, **_kwargs):
                return default

        catalog = [(p, m) for p, prov in setup.PROVIDERS.items() if prov.get('websocket_endpoint')
                   for m in setup.get_models_for_backend(p, 'realtime-ws')]
        # NeMo (first entry after the cloud catalog), default URL, default model
        answers = iter([str(len(catalog) + 1), '', ''])
        with (
            mock.patch.object(setup, "Prompt", Answers),
            mock.patch.object(setup, "Confirm", Confirms),
            mock.patch.object(setup, "save_credential"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            provider_id, model_id, api_key, custom_config = setup._prompt_realtime_provider_model_selection()
        config = setup._generate_remote_config(provider_id, model_id, api_key, custom_config,
                                               backend_type='realtime-ws')
        self.assertEqual((provider_id, model_id, api_key), ('custom', 'nemotron-speech-streaming-en-0.6b', None))
        self.assertEqual(config['websocket_url'], 'ws://127.0.0.1:8080/v1/realtime')
        self.assertEqual(config['websocket_session_format'], 'flat')
        self.assertEqual(config['websocket_sample_rate'], 16000)
        self.assertEqual(config['websocket_live_text'], 'append_only')
        self.assertIsNone(config['websocket_protocol'])
        self.assertTrue(config['realtime_live_typing'])

    def test_rest_custom_without_key_drops_the_previous_provider(self):
        stale = {'rest_api_provider': 'openai'}
        config = self._switch(stale, 'custom', None, None, {'endpoint': 'http://localhost:9000/asr'})
        self.assertIsNone(config['rest_api_provider'])

    def test_rest_switch_clears_the_legacy_plaintext_key(self):
        # With no provider, the backend falls back to rest_api_key.
        stale = {'rest_api_key': 'sk-openai-legacy'}
        for args in (('custom', None, None, {'endpoint': 'http://localhost:9000/asr'}),
                     ('openai', 'whisper-1', 'sk')):
            with self.subTest(provider=args[0]):
                self.assertIsNone(self._switch(stale, *args)['rest_api_key'])

    def test_rest_custom_rerun_keeps_the_saved_key_on_enter(self):
        class Answers:
            @staticmethod
            def ask(prompt, choices=None, default=None, **_kwargs):
                if choices:
                    return choices[-1]  # "Customize your own backend"
                return 'http://localhost:9000/asr' if prompt == 'Endpoint URL' else ''

        class AcceptDefaults:
            @staticmethod
            def ask(_prompt, default=None, **_kwargs):
                return default

        with (
            mock.patch.object(setup, "Prompt", Answers),
            mock.patch.object(setup, "Confirm", AcceptDefaults),
            mock.patch.object(setup, "get_credential", return_value="sk-custom-saved"),
            mock.patch.object(setup, "save_credential") as save,
            mock.patch.object(setup.getpass, "getpass") as getpass,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            provider_id, model_id, api_key, custom_config = setup._prompt_remote_provider_selection()
        getpass.assert_not_called()
        save.assert_not_called()
        config = setup._generate_remote_config(provider_id, model_id, api_key, custom_config)
        self.assertEqual(config['rest_api_provider'], 'custom')

    def _run_rest_preset(self, answers, confirms=None, saved_key=None):
        class Answers:
            @staticmethod
            def ask(prompt, choices=None, default=None, **_kwargs):
                if choices:
                    rest = [(p, m) for p, _n, m in setup.list_providers()
                            if setup.get_models_for_backend(p, 'rest-api')]
                    return str(len(rest) + 1)  # first self-hosted preset
                return answers.get(prompt) or default

        class Confirms:
            @staticmethod
            def ask(prompt, default=None, **_kwargs):
                return (confirms or {}).get(prompt, default)

        with (
            mock.patch.object(setup, "Prompt", Answers),
            mock.patch.object(setup, "Confirm", Confirms),
            mock.patch.object(setup, "get_credential", return_value=saved_key),
            mock.patch.object(setup, "save_credential") as save,
            mock.patch.object(setup.getpass, "getpass", return_value="server-key"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = setup._prompt_remote_provider_selection()
        return result, save

    def test_rest_cohere_preset_fills_the_server_shape(self):
        (provider_id, model_id, api_key, custom_config), save = self._run_rest_preset({})
        config = setup._generate_remote_config(provider_id, model_id, api_key, custom_config)
        save.assert_not_called()
        self.assertEqual((provider_id, model_id, api_key),
                         ('custom', 'CohereLabs/cohere-transcribe-2.0-nano-vllm', None))
        self.assertEqual(config['rest_endpoint_url'], 'http://127.0.0.1:8000/v1/audio/transcriptions')
        self.assertEqual(config['rest_body'], {'model': 'CohereLabs/cohere-transcribe-2.0-nano-vllm'})
        self.assertEqual(config['rest_headers'], {})
        self.assertIsNone(config['rest_api_provider'])
        self.assertEqual(config['language'], 'en')

    def test_rest_cohere_preset_with_key_and_served_name(self):
        answers = {'Endpoint URL': 'https://llm.example.lan/v1/audio/transcriptions',
                   'Model': 'transcribe-nano', 'Language': 'fr'}
        confirms = {'API key? Needed if the server or a proxy in front of it checks one': True}
        (provider_id, model_id, api_key, custom_config), save = self._run_rest_preset(answers, confirms)
        config = setup._generate_remote_config(provider_id, model_id, api_key, custom_config)
        save.assert_called_once_with('custom', 'server-key')
        self.assertEqual(config['rest_api_provider'], 'custom')
        self.assertEqual(config['rest_endpoint_url'], 'https://llm.example.lan/v1/audio/transcriptions')
        self.assertEqual(config['rest_body'], {'model': 'transcribe-nano'})
        self.assertEqual(config['language'], 'fr')

    def test_rest_custom_backend_leaves_language_alone(self):
        config = self._switch({'language': 'de'}, 'custom', None, None, {'endpoint': 'http://localhost:9000/asr'})
        self.assertEqual(config['language'], 'de')

    def test_rest_elevenlabs_scribe_v2_config(self):
        config = self._switch({}, 'elevenlabs', 'scribe_v2', 'el-key')
        self.assertEqual(config['rest_endpoint_url'], 'https://api.elevenlabs.io/v1/speech-to-text')
        self.assertEqual(config['rest_api_provider'], 'elevenlabs')
        self.assertEqual(config['rest_body'], {'model_id': 'scribe_v2'})

    def test_rest_known_provider_drops_custom_headers(self):
        stale = {'rest_headers': {'Authorization': 'Bearer custom-secret'}}
        config = self._switch(stale, 'openai', 'whisper-1', 'sk')
        self.assertEqual(config['rest_headers'], {})

    def test_rest_custom_without_body_drops_the_previous_body(self):
        stale = {'rest_body': {'model': 'whisper-1'}}
        config = self._switch(stale, 'custom', None, 'key', {'endpoint': 'http://localhost:9000/asr'})
        self.assertEqual(config['rest_body'], {})

    def test_rest_custom_switch_clears_stale_fallback_endpoints(self):
        # A fallback left from a previous provider would receive the new
        # provider's credential; setup_config merges, so it must be reset.
        stale = {'rest_fallback_endpoint_urls': ['https://old.example/v1/audio/transcriptions']}
        config = self._switch(stale, 'custom', None, 'key', {'endpoint': 'http://localhost:9000/asr'})
        self.assertEqual(config['rest_fallback_endpoint_urls'], [])

    def test_rest_rerun_on_same_endpoint_keeps_fallbacks(self):
        fallbacks = ['https://mirror.example/v1/audio/transcriptions']
        stale = {'rest_endpoint_url': 'http://localhost:9000/asr', 'rest_api_provider': 'custom',
                 'rest_fallback_endpoint_urls': fallbacks}
        config = self._switch(stale, 'custom', None, 'key', {'endpoint': 'http://localhost:9000/asr'},
                              existing_cfg=stale)
        self.assertEqual(config['rest_fallback_endpoint_urls'], fallbacks)

    def test_rest_endpoint_change_clears_fallbacks_with_warning(self):
        stale = {'rest_endpoint_url': 'http://localhost:9000/asr', 'rest_api_provider': 'custom',
                 'rest_fallback_endpoint_urls': ['https://mirror.example/v1/audio/transcriptions']}
        with mock.patch.object(setup, 'log_warning') as warn:
            config = self._switch(stale, 'openai', 'whisper-1', 'sk', existing_cfg=stale)
        self.assertEqual(config['rest_fallback_endpoint_urls'], [])
        warn.assert_called_once()

    def test_rest_known_provider_switch_clears_stale_fallback_endpoints(self):
        stale = {'rest_fallback_endpoint_urls': ['https://old.example/v1/audio/transcriptions']}
        config = self._switch(stale, 'openai', 'whisper-1', 'sk')
        self.assertEqual(config['rest_fallback_endpoint_urls'], [])


class ConfigDefaultTests(unittest.TestCase):
    def test_defaults_match_schema_for_new_settings(self):
        with mock.patch.object(ConfigManager, "_ensure_config_dir"), \
                mock.patch.object(ConfigManager, "_load_config"):
            defaults = ConfigManager().get_all_settings()

        self.assertEqual(defaults["audio_volume"], 0.5)
        self.assertEqual(defaults["error_sound_volume"], 0.5)
        self.assertEqual(defaults["task"], "transcribe")
        self.assertEqual(defaults["sampling_strategy"], "beam_search")
        self.assertEqual(defaults["beam_size"], 5)
        self.assertFalse(defaults["prefer_clipboard_paste"])
        self.assertEqual(defaults["applications"], {})

    def test_config_command_routes_focused_window_helper(self):
        with mock.patch.object(config, "show_focused_window_config_identifiers") as helper:
            config.config_command("focused-window")

        helper.assert_called_once_with()


class UninstallYdotoolOwnershipTests(unittest.TestCase):
    def _make_ydotool_unit(self, unit_text):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        user_systemd = root / "systemd"
        user_systemd.mkdir()
        ydotool_unit = user_systemd / systemd.YDOTOOL_UNIT
        ydotool_unit.write_text(unit_text, encoding="utf-8")
        return root, user_systemd, ydotool_unit

    def _run_uninstall_with_ydotool_unit(self, unit_text):
        root, user_systemd, ydotool_unit = self._make_ydotool_unit(unit_text)

        calls = []

        def fake_run_command(cmd, **kwargs):
            calls.append(cmd)
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        redirected_paths = {
            "USER_SYSTEMD_DIR": user_systemd,
            "USER_HOME": root / "missing-home",
            "USER_CONFIG_DIR": root / "missing-config",
            "VENV_DIR": root / "missing-venv",
            "PYWHISPERCPP_SRC_DIR": root / "missing-src",
            "PYWHISPERCPP_MODELS_DIR": root / "missing-models",
            "STATE_DIR": root / "missing-state",
            "CREDENTIALS_FILE": root / "missing-creds",
            "USER_BASE": root / "missing-user-base",
        }
        self.assertEqual(
            _unredirected_path_globals(uninstall, redirected_paths),
            [],
            "uninstall gained a filesystem path this test does not redirect; it "
            "would operate on the real machine",
        )

        patches = [
            mock.patch.object(uninstall, name, value)
            for name, value in redirected_paths.items()
        ]
        patches += [
            mock.patch.object(uninstall, "run_command", side_effect=fake_run_command),
            mock.patch.object(systemd, "run_command", side_effect=fake_run_command),
        ]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            uninstall.uninstall_command(skip_permissions=True, yes=True)

        return ydotool_unit, calls

    def _run_migration_with_ydotool_unit(self, unit_text):
        _root, user_systemd, ydotool_unit = self._make_ydotool_unit(unit_text)
        calls = []

        def fake_run_command(cmd, **kwargs):
            calls.append(cmd)
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        with mock.patch.object(systemd, "USER_SYSTEMD_DIR", user_systemd), \
                mock.patch.object(systemd, "run_command", side_effect=fake_run_command):
            systemd._migrate_remove_managed_ydotool_unit()

        return ydotool_unit, calls

    def test_migration_removes_hyprwhspr_managed_ydotool_unit(self):
        unit, calls = self._run_migration_with_ydotool_unit(
            "[Unit]\nDescription=ydotoold\n# deployed by hyprwhspr\n"
        )

        self.assertFalse(unit.exists())
        self.assertIn(
            ["systemctl", "--user", "disable", "--now", systemd.YDOTOOL_UNIT],
            calls,
        )
        self.assertIn(["systemctl", "--user", "daemon-reload"], calls)

    def test_migration_leaves_foreign_ydotool_unit_untouched(self):
        unit, calls = self._run_migration_with_ydotool_unit(
            "[Unit]\nDescription=user-owned ydotoold\n"
        )

        self.assertTrue(unit.exists())
        self.assertEqual(calls, [])

    def test_uninstall_removes_hyprwhspr_managed_ydotool_unit(self):
        unit, calls = self._run_uninstall_with_ydotool_unit(
            "[Unit]\nDescription=ydotoold\n# Managed by hyprwhspr\n"
        )

        self.assertFalse(unit.exists())
        self.assertIn(["systemctl", "--user", "stop", uninstall.YDOTOOL_UNIT], calls)
        self.assertIn(["systemctl", "--user", "disable", uninstall.YDOTOOL_UNIT], calls)

    def test_uninstall_leaves_foreign_ydotool_unit_untouched(self):
        unit, calls = self._run_uninstall_with_ydotool_unit(
            "[Unit]\nDescription=user-owned ydotoold\n"
        )

        self.assertTrue(unit.exists())
        self.assertNotIn(["systemctl", "--user", "stop", uninstall.YDOTOOL_UNIT], calls)
        self.assertNotIn(["systemctl", "--user", "disable", uninstall.YDOTOOL_UNIT], calls)


class HyprlandBindingSetupTests(unittest.TestCase):
    def test_bindings_use_install_root_and_reload_active_hyprland(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hypr_dir = root / ".config" / "hypr"
            hypr_dir.mkdir(parents=True)
            bindings_file = hypr_dir / "bindings.conf"
            bindings_file.write_text("", encoding="utf-8")
            calls = []

            def fake_run_command(cmd, **kwargs):
                calls.append(cmd)
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch.object(install, "USER_HOME", root), \
                    mock.patch.object(install, "HYPRWHSPR_ROOT", "/opt/hyprwhspr"), \
                    mock.patch.object(install.shutil, "which", return_value="/usr/bin/hyprctl"), \
                    mock.patch.dict(install.os.environ, {"HYPRLAND_INSTANCE_SIGNATURE": "abc"}, clear=True), \
                    mock.patch.object(install, "run_command", side_effect=fake_run_command):
                self.assertTrue(install._setup_hyprland_bindings())

            content = bindings_file.read_text(encoding="utf-8")
            self.assertIn("/opt/hyprwhspr/config/hyprland/hyprwhspr-tray.sh record", content)
            self.assertIn(["hyprctl", "reload"], calls)

    def test_lua_config_gets_snippet_instead_of_unloaded_conf_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hypr_dir = root / ".config" / "hypr"
            hypr_dir.mkdir(parents=True)
            lua_config = hypr_dir / "hyprland.lua"
            lua_config.write_text('hl.bind("SUPER + Q", hl.dsp.exec_cmd("kitty"))\n', encoding="utf-8")
            hyprland_conf = hypr_dir / "hyprland.conf"
            hyprland_conf.write_text("", encoding="utf-8")
            output = io.StringIO()

            with mock.patch.object(install, "USER_HOME", root), \
                    mock.patch.object(install, "HYPRWHSPR_ROOT", "/opt/hyprwhspr"), \
                    mock.patch.object(install.shutil, "which", return_value="/usr/bin/hyprctl"), \
                    mock.patch.dict(install.os.environ, {"HYPRLAND_INSTANCE_SIGNATURE": "abc"}, clear=True), \
                    mock.patch.object(install, "run_command") as run_command, \
                    contextlib.redirect_stdout(output):
                self.assertFalse(install._setup_hyprland_bindings())

            run_command.assert_not_called()
            self.assertFalse((hypr_dir / "bindings.conf").exists())
            self.assertEqual(hyprland_conf.read_text(encoding="utf-8"), "")
            self.assertIn(
                'hl.bind("SUPER + ALT + D", hl.dsp.exec_cmd("/opt/hyprwhspr/config/hyprland/hyprwhspr-tray.sh record")',
                output.getvalue())

    def test_existing_lua_binding_still_gets_manual_instructions(self):
        # Text matches cannot prove Lua code runs, so never report success.
        binding = 'hl.bind("SUPER + ALT + D", hl.dsp.exec_cmd("/opt/hyprwhspr/config/hyprland/hyprwhspr-tray.sh record")'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hypr_dir = root / "xdg" / "hypr"
            hypr_dir.mkdir(parents=True)
            main = hypr_dir / "hyprland.lua"
            main.write_text(binding + ")\n", encoding="utf-8")
            output = io.StringIO()

            with mock.patch.object(install, "USER_HOME", root), \
                    mock.patch.object(install, "HYPRWHSPR_ROOT", "/opt/hyprwhspr"), \
                    mock.patch.dict(install.os.environ, {"XDG_CONFIG_HOME": str(root / "xdg")}, clear=True), \
                    mock.patch.object(install, "run_command") as run_command, \
                    contextlib.redirect_stdout(output):
                self.assertTrue(install._hyprland_uses_lua())
                self.assertFalse(install._setup_hyprland_bindings())

            run_command.assert_not_called()
            self.assertFalse((hypr_dir / "bindings.conf").exists())
            self.assertFalse((root / ".config").exists())
            self.assertEqual(main.read_text(encoding="utf-8"), binding + ")\n")
            self.assertIn("The shortcut stays off", output.getvalue())
            self.assertIn(binding, output.getvalue())


class SetupTrayPromptTests(unittest.TestCase):
    def test_not_asked_when_a_bar_integration_was_chosen(self):
        with mock.patch.object(setup, "Confirm") as confirm:
            self.assertIsNone(setup._prompt_tray_icon({}, bar_chosen=True))
        confirm.ask.assert_not_called()

    def test_offered_without_a_bar_integration(self):
        with mock.patch.object(setup, "Confirm") as confirm, \
             contextlib.redirect_stdout(io.StringIO()):
            confirm.ask.return_value = True
            self.assertTrue(setup._prompt_tray_icon({}, bar_chosen=False))
        self.assertTrue(confirm.ask.call_args.kwargs["default"])

    def test_offer_defaults_to_the_stored_choice(self):
        with mock.patch.object(setup, "Confirm") as confirm, \
             contextlib.redirect_stdout(io.StringIO()):
            setup._prompt_tray_icon({"tray_icon_enabled": False}, bar_chosen=False)
        self.assertFalse(confirm.ask.call_args.kwargs["default"])

if __name__ == "__main__":
    unittest.main()
