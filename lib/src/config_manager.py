"""
Configuration manager for hyprwhspr
Handles loading, saving, and managing application settings
"""

import copy
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict

try:
    from .hallucination import DEFAULT_HALLUCINATION_MARKERS
except ImportError:
    from hallucination import DEFAULT_HALLUCINATION_MARKERS


# Environment variable substitution: ${VAR} -> value of $VAR, or literal token if unset.
# Applied lazily in get_setting() so save_config preserves the original tokens.
_ENV_PATTERN = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}')

# Shipped as 'whisper_prompt' until it moved to 'whisper_prompt_en'; configs
# written before sparse saving still carry a literal copy.
ENGLISH_PROMPT = 'Transcribe with proper capitalization, including sentence beginnings, proper nouns, titles, and standard English capitalization rules.'


def expand_env(value: Any) -> Any:
    """Recursively expand ${VAR} in strings. Non-strings pass through."""
    if isinstance(value, str):
        def repl(m: 're.Match[str]') -> str:
            env_val = os.environ.get(m.group(1))
            return env_val if env_val is not None else m.group(0)

        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value

try:
    from .paths import CONFIG_DIR, CONFIG_FILE, TEMP_DIR
except ImportError:
    from paths import CONFIG_DIR, CONFIG_FILE, TEMP_DIR


def build_default_config():
    """Construct fresh defaults without touching configuration or services."""
    # Default configuration values - minimal set for hyprwhspr
    return {
        'primary_shortcut': 'SUPER+ALT+D',
        'secondary_shortcut': None,  # Optional secondary hotkey for language-specific recording (e.g., "SUPER+ALT+I")
        'secondary_language': None,  # Language code for secondary shortcut (e.g., "it", "en", "fr", etc.)
        'cancel_shortcut': None,  # Optional shortcut to cancel recording and discard audio (e.g., "SUPER+ESCAPE")
        'hyprland_cancel_key': None,  # Hyprland: key bound only while recording to cancel it (e.g., "escape")
        'recording_mode': 'toggle',  # 'toggle' | 'push_to_talk' | 'auto' | 'continuous' (auto-paste on silence)
        'continuous_silence_seconds': 2.0,  # Seconds of silence before auto-pasting in continuous mode
        'continuous_silence_threshold': 0,  # RMS silence threshold; 0 = auto-calibrate from noise floor at session start
        'silence_timeout': 0,   # Auto-stop after N seconds of silence in toggle/auto/continuous modes; 0 = disabled (arms only after speech)
        'push_to_talk_lock_seconds': 0.0,  # Push-to-talk hold-to-lock: seconds of hold before the recording latches on (hands-free); 0 = disabled
        'grab_keys': False,     # Exclusive keyboard grab (false = safer, true = suppress shortcut from other apps)
        'external_bindings': False,  # A compositor or hotkey daemon drives recording; disables GlobalShortcuts
        'selected_device_path': None,  # Specific keyboard device path (e.g., '/dev/input/event3')
        'selected_device_name': None,  # Specific keyboard device name (e.g., 'USB Keyboard') - takes priority over path if both set
        # Watch for keyboards plugged in after startup (pyudev) and attach
        # them live, so docked/Bluetooth/USB keyboards work without a service
        # restart. True (default) enables this for any keyboard that passes
        # the same checks as startup discovery.
        'keyboard_hotplug': True,
        # Optional allowlist of keyboard device names. Restricts which
        # devices are grabbed at startup AND on hotplug — mice/media
        # controllers that advertise keyboard-shaped capabilities are
        # skipped.  Null (default) = no filter.
        'keyboard_device_names': None,
        # Audio device persistence (for reliable device matching across reboots)
        'audio_device_id': None,        # PortAudio index, or a PulseAudio/PipeWire source name (pactl list short sources)
        'audio_device_name': None,      # Device/source name substring (more stable across reboots); 'hw:' prefix opts into raw ALSA
        'audio_device_vendor_id': None, # USB vendor ID (most stable, from udev)
        'audio_device_model_id': None,  # USB model ID (most stable, from udev)
        'model': 'base',
        'language': None,       # Language code for transcription (None = auto-detect, or 'en', 'nl', 'fr', etc.)
        'word_overrides': {'hyper whisper': 'hyprwhspr'},  # {"original": "replacement"}
        'filter_filler_words': False,  # Remove common filler words (uh, um, er, etc.)
        'filler_words': ['uh', 'um', 'er', 'ah', 'eh', 'hmm', 'hm', 'mm', 'mhm'],  # Filler words to remove
        'symbol_replacements': True,  # Enable built-in speech-to-symbol replacements (e.g., "quote" → ")
        # Space after each transcription: true, false, or "auto" (skip it when
        # the text ends in a CJK character, where the space is a stray artifact)
        'append_trailing_space': 'auto',
        # Stock phrases Whisper emits for non-speech audio. Configurable because
        # "you" is both the most common phantom and a real one-word dictation.
        'hallucination_markers': list(DEFAULT_HALLUCINATION_MARKERS),
        # A prompt written in one language pulls the decoder toward that
        # language, so the shipped default is scoped to English audio.
        'whisper_prompt': '',
        'whisper_prompt_en': ENGLISH_PROMPT,
        'task': 'transcribe',  # "transcribe" (source language) or "translate" (to English)
        'sampling_strategy': 'beam_search',  # "beam_search" or "greedy" for Whisper decoding
        'beam_size': 5,  # Number of candidates tracked when using beam search
        'threads': min(8, os.cpu_count() or 4),  # whisper.cpp / llama.cpp worker threads
        # Shell command run after preprocessing, before paste. Stdin
        # receives the transcription; non-empty stdout replaces it.
        # Empty stdout leaves text unchanged (observer-only hooks).
        # Null disables the hook.
        # Clean each dictation with a fast LLM (OpenAI-compatible endpoint, e.g. a LiteLLM proxy).
        # Off until llm_cleanup_url and llm_cleanup_model are both set; any failure pastes the raw text.
        'llm_cleanup_url': None,              # e.g. "http://localhost:4000/v1"
        'llm_cleanup_model': None,            # model name as the endpoint knows it
        'llm_cleanup_api_key_file': None,     # file holding the key; else $HYPRWHSPR_CLEANUP_API_KEY
        'llm_cleanup_timeout': 2.5,           # seconds before the raw text is pasted instead
        'llm_cleanup_temperature': 0,         # null leaves it to the model (some accept only their own)
        'llm_cleanup_reasoning_effort': None, # "none" turns a reasoning model's thinking off where supported
        'post_transcription_hook': None,
        'post_transcription_hook_timeout': 5.0,  # Positive timeout in seconds
        'clipboard_behavior': 'restore',  # After a paste: "restore" | "keep" | "clear"
        'clipboard_clear_delay': 5.0,  # Seconds after a paste before restoring or clearing the clipboard
        'clipboard_settle_delay': 0.15,  # Seconds between clipboard copy and paste shortcut
        # Values: "super" | "ctrl_shift" | "ctrl" | null (auto-detect)
        # null = auto-detect: terminals get Ctrl+Shift+V, other apps get Ctrl+V
        'paste_mode': None,
        # Hyprland only: auto keeps native dispatch and fallbacks; ydotool is exclusive.
        'hyprland_paste_backend': 'auto',
        # Wayland/XKB keycode as printed by `wev` for the key that types 'v'.
        # If set, hyprwhspr will convert it to Linux evdev by subtracting 8.
        # This avoids users having to do the math themselves.
        'paste_keycode_wev': None,
        # ydotool sends Linux evdev keycodes (physical keys), not keysyms/characters.
        # Default 47 = KEY_V (works on QWERTY; on other layouts set this to the keycode
        # for the physical key that produces 'v' on your layout).
        'paste_keycode': 47,
        # Override the physical evdev keys used for logical modifiers by the
        # ydotool backend, e.g. {"ctrl": "capslock"} for an XKB Ctrl/Caps swap.
        'ydotool_modifier_overrides': {},
        # Per-application injection behavior. Keys match normalized focused
        # window identifiers. Example: {"emacs": {"auto_paste": "ctrl+y"}}
        # or {"some-app": {"auto_paste": False}} to disable injection entirely
        # (nothing pasted, clipboard left untouched).
        'applications': {},
        # Back-compat for older configs (used only if paste_mode is absent):
        'shift_paste': None,  # true = Ctrl+Shift+V, false = Ctrl+V; None = use auto-detect
        # Direct-type injection mode (bypasses clipboard entirely)
        # null (default) = clipboard + paste keystroke (existing behavior)
        # "wtype"         = wtype -- <text>  (native Wayland, works in Kitty-protocol terminals)
        # "ydotool_type"  = ydotool type -- <text>  (works in Kitty-protocol terminals)
        'inject_mode': None,
        'prefer_clipboard_paste': False,  # Force clipboard paste instead of direct typing on GNOME/Mutter
        # Transcription backend settings
        'transcription_backend': 'pywhispercpp',  # "pywhispercpp" (or "cpu"/"nvidia"/"vulkan"/"amd") or "rest-api"
        'parakeet_cpp_device': 'auto',  # auto | cpu | vulkan
        'qwen3_asr_model': '1.7b-q8_0',       # Quality-first Q8 decoder/projector pair
        'qwen3_asr_device': 'auto',           # 'auto' | 'cpu' | 'vulkan' (no Linux CUDA build upstream)
        'qwen3_asr_timeout': 180,              # Sidecar request timeout (1-600 seconds)
        'qwen3_asr_ctx_size': 8192,            # llama-server --ctx-size (512-65536); null = llama.cpp default (32000)
        'rest_endpoint_url': None,         # Full HTTP or HTTPS URL for remote transcription
        'rest_fallback_endpoint_urls': [],  # Ordered fallback URLs for retryable REST failures
        'rest_api_provider': None,          # Provider identifier for credential lookup (e.g., 'openai', 'groq', 'custom')
        'rest_api_key': None,              # DEPRECATED: Optional API key for authentication (kept for backward compatibility)
        'rest_headers': {},                # Additional HTTP headers for remote transcription
        'rest_body': {},                   # Additional body fields for remote transcription
        'rest_timeout': 30,                # Request timeout in seconds
        'rest_audio_format': 'wav',        # Unused: REST uploads are always WAV
        # WebSocket realtime backend settings
        'websocket_provider': None,        # Provider identifier for credential lookup (e.g., 'openai', 'google', 'elevenlabs')
        'websocket_model': None,           # Model identifier (e.g., 'gpt-transcribe')
        'websocket_url': None,             # Optional: explicit WebSocket URL (auto-derived if None)
        'websocket_protocol': None,        # Custom endpoints: 'openai-realtime' (None) | 'phonon' | 'deepgram'
        'websocket_sample_rate': None,     # Custom endpoints: audio rate sent (None: protocol default)
        'websocket_session_format': None,  # Custom openai-realtime: 'nested' (GA) | 'flat' (NeMo-Speech.cpp)
        'websocket_live_text': None,       # Custom endpoints: 'none' | 'revisable' | 'append_only'
        'realtime_live_typing': False,     # Type append-only live text while speaking
        'elevenlabs_no_verbatim': False,   # ElevenLabs realtime: drop fillers, false starts and disfluencies
        'realtime_timeout': 30,            # Completion timeout (seconds)
        'realtime_buffer_max_seconds': 5,  # Max buffer before dropping chunks
        'realtime_mode': 'transcribe',      # 'transcribe' (speech-to-text) or 'converse' (voice-to-AI)
        'realtime_transcription_session_type': 'transcription',  # 'realtime' for proxies requiring a full session
        'realtime_transcription_delay': 'low',  # OpenAI continuous transcription delay: minimal|low|medium|high|xhigh
        'realtime_transcription_languages': None,  # Expected input languages for GPT Transcribe/Live; explicit language wins
        'realtime_conversation_history': 'turn',  # OpenAI converse mode: session|turn
        'model_idle_unload_minutes': 0,  # Unload a local model after this many idle minutes; 0 = never. Loads again as the next recording starts
        'model_load_on_startup': True,   # false = load a local model on the first recording
        # whisper.cpp (pywhispercpp) backend settings
        'pywhispercpp_use_vad': False,               # Native Silero VAD (strips silence, reduces hallucinations); auto-downloads ~1MB ggml-silero model when enabled
        # ONNX-ASR backend settings (CPU-optimized)
        'onnx_asr_model': 'nemo-parakeet-tdt-0.6b-v3',  # Parakeet default; orukeet is an optional INT8 fine-tune
        'onnx_asr_quantization': 'int8',             # INT8 quantization for CPU performance (or None for fp32)
        'onnx_asr_use_vad': True,                    # Use VAD for long recordings (>30s)
        'onnx_asr_vad_min_duration': 30,             # Only use ONNX VAD for recordings at least this many seconds long
        'onnx_asr_vad_batch_size': 1,                # VAD segments per inference; more holds more memory
        # faster-whisper backend settings (CTranslate2, NVIDIA CUDA)
        'faster_whisper_model': 'base',          # Model name (e.g., 'base', 'small', 'large-v3-turbo')
        'faster_whisper_device': 'auto',         # 'auto' | 'cuda' | 'cpu'
        'faster_whisper_compute_type': 'auto',   # 'auto' → int8 (CUDA and CPU)
        'faster_whisper_vad_filter': True,       # Enable Silero VAD (strips silence, reduces hallucinations)
        # Cohere Transcribe backend settings (transformers, CUDA/CPU)
        'cohere_transcribe_model': 'auto',       # 'auto' (2.0 on a 6 GB+ NVIDIA GPU, else Nano) | '2.0-nano' | '2.0'
        'cohere_transcribe_mode': 'clean',       # 'clean' drops fillers | 'verbatim'
        'cohere_transcribe_device': 'auto',      # 'auto' | 'cuda' | 'cpu'
        'cohere_transcribe_dtype': 'bfloat16',   # 'bfloat16' | 'float32' — bfloat16 halves VRAM without float16 overflow in attention masking
        # Audio feedback settings
        'audio_feedback': True,              # Play sounds on recording start/stop/error
        'audio_volume': 0.5,                 # Master audio feedback volume (0.0-1.0)
        'start_sound_volume': 1.0,           # Volume multiplier for start sound
        'stop_sound_volume': 1.0,            # Volume multiplier for stop sound
        'error_sound_volume': 0.5,           # Volume multiplier for error sound
        'start_sound_path': None,            # Custom path for start sound (None = built-in ping-up.ogg)
        'stop_sound_path': None,             # Custom path for stop sound (None = built-in ping-down.ogg)
        'error_sound_path': None,            # Custom path for error sound (None = built-in ping-error.ogg)
        # Visual feedback settings
        'mic_osd_enabled': True,             # Show recording status as an overlay or notification
        'mic_osd_style': 'waveform',         # Overlay style: 'waveform', 'vu_meter' or 'pill'
        'tray_icon_enabled': False,          # Show a system tray icon (StatusNotifierItem) while running
        # Live transcript above the pill OSD (ElevenLabs Scribe v2 Realtime)
        'mic_osd_pill_transcript_enabled': False,
        'mic_osd_pill_transcript_word_limit': 4,
        'mic_osd_pill_transcript_idle_timeout_ms': 1400,
        # Which desktop alerts are sent: 'all', 'action_required' (problems and
        # command results, no automatic lifecycle announcements) or 'off'.
        # Recording status is separate: mic_osd_enabled.
        'notification_level': 'all',
        # Requested temporary-alert duration (ms); explicit close waits at least
        # 4000 ms, even for 0. Retained errors ignore this; desktop timing may vary.
        'notification_timeout_ms': 5000,
        'mute_detection': True,              # Enable mute detection to cancel recording when mic is muted
        # Audio ducking settings
        'audio_ducking': False,              # Quiet other audio during recording
        'audio_ducking_mode': 'duck',        # 'duck' (lower volume) or 'pause' (pause MPRIS players, duck the rest)
        'audio_ducking_percent': 50,         # How much to reduce BY (50 = reduce to 50% of original)
        # Post-paste behavior
        'auto_submit': False,                # Send Enter key after pasting text (for chat/search inputs)
        # Long-form recording mode settings
        'long_form_submit_shortcut': None,   # Shortcut to submit long-form recording (e.g., "Super+Return")
        'long_form_temp_limit_mb': 500,      # Max temp storage in MB for long-form segments
        'long_form_auto_save_interval': 300, # Auto-save interval in seconds (default: 5 minutes)
        # Audio stream cold-start recovery
        # How long (seconds) to wait between stream.start() retries when PortAudio times out.
        # Increase this if your USB mic frequently fails on the first recording after idle.
        'stream_start_retry_delay': 1.5,
        # Keep a silent audio stream open between recordings to prevent ALSA cold-start
        # timeouts on some hardware. Disabled by default because active input streams
        # trigger the microphone-in-use indicator on many desktops (GNOME, Ubuntu, etc.).
        # Enable only if you see paTimedOut errors on your first recording after idle.
        'keepalive_stream': False,
        # Keep the last 3 raw recordings in $XDG_RUNTIME_DIR/hyprwhspr/recordings
        'debug_recordings': False
    }


# Read on load as an alias of external_bindings; never written back.
LEGACY_BINDINGS_KEY = 'use_hypr_bindings'


def normalize_legacy_config(config):
    """Return a normalized copy and migration descriptions; never persist."""
    loaded_config = copy.deepcopy(config)
    # Strip $schema key so it doesn't pollute self.config
    loaded_config.pop('$schema', None)

    # Migrate old push_to_talk config to recording_mode (before merging with defaults)
    # Check the original loaded_config, not self.config (which has defaults merged)
    migrations = []
    if 'push_to_talk' in loaded_config and 'recording_mode' not in loaded_config:
        if loaded_config['push_to_talk']:
            loaded_config['recording_mode'] = 'push_to_talk'
        else:
            loaded_config['recording_mode'] = 'toggle'
        # Remove old push_to_talk key from loaded config
        del loaded_config['push_to_talk']
        migrations.append("'push_to_talk' -> 'recording_mode'")

    # Migrate old audio_device config key to audio_device_id
    if 'audio_device' in loaded_config and 'audio_device_id' not in loaded_config:
        loaded_config['audio_device_id'] = loaded_config['audio_device']
        del loaded_config['audio_device']
        migrations.append("'audio_device' -> 'audio_device_id'")

    # The setting predates support for compositors other than Hyprland.
    if LEGACY_BINDINGS_KEY in loaded_config:
        legacy = loaded_config.pop(LEGACY_BINDINGS_KEY)
        if 'external_bindings' not in loaded_config:
            loaded_config['external_bindings'] = legacy
            migrations.append(f"'{LEGACY_BINDINGS_KEY}' -> 'external_bindings'")
        elif loaded_config['external_bindings'] != legacy:
            migrations.append(f"'{LEGACY_BINDINGS_KEY}' dropped; 'external_bindings' wins")
        else:
            migrations.append(f"'{LEGACY_BINDINGS_KEY}' dropped")

    # The boolean predates 'keep'; false always meant restore.
    if isinstance(loaded_config.get('clipboard_behavior'), bool):
        mode = 'clear' if loaded_config['clipboard_behavior'] else 'restore'
        loaded_config['clipboard_behavior'] = mode
        migrations.append(f"'clipboard_behavior' -> '{mode}'")

    # Drop an inherited copy of the old English default so it stops
    # being read as a deliberate all-languages prompt
    if loaded_config.get('whisper_prompt') == ENGLISH_PROMPT:
        del loaded_config['whisper_prompt']
        migrations.append("'whisper_prompt' -> 'whisper_prompt_en'")

    return loaded_config, migrations


class ConfigManager:
    """Manages application configuration and settings"""

    SCHEMA_URL = "https://raw.githubusercontent.com/goodroot/hyprwhspr/main/share/config.schema.json"

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.default_config = build_default_config()

        # Set up config directory and file path
        self.config_dir = CONFIG_DIR
        self.config_file = CONFIG_FILE
        
        # Current configuration (starts with defaults)
        # Deep copy so mutable values (dicts, lists) aren't shared references
        self.config = copy.deepcopy(self.default_config)
        
        # Ensure config directory exists
        self._ensure_config_dir()
        
        # Load existing configuration
        self._load_config()
    
    def _ensure_config_dir(self):
        """Ensure the configuration directory exists"""
        try:
            self.config_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            print(f"Warning: Could not create config directory: {e}")
    
    def _load_config(self):
        """Load configuration from file"""
        try:
            if self.config_file.exists():
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    loaded_config = json.load(f)
                    
                loaded_config, migrations = normalize_legacy_config(loaded_config)

                # Merge loaded config with defaults (preserving any new default keys)
                self.config.update(loaded_config)

                # Attempt automatic migration of API key if needed
                self.migrate_api_key_to_credential_manager()

                # Save migrated config if migration occurred
                if migrations:
                    self.save_config()
                    if self.verbose:
                        print(f"Migrated config: {', '.join(migrations)}")
                
                if self.verbose:
                    print(f"Configuration loaded from {self.config_file}")
            else:
                if self.verbose:
                    print("No existing configuration found, using defaults")
                # Nix's starting selection applies only to a missing file. Sparse
                # existing configs must continue to resolve through shared defaults.
                try:
                    from .installation import is_nix_install, nix_backends
                except ImportError:
                    from installation import is_nix_install, nix_backends
                if is_nix_install() and 'cohere-transcribe' in nix_backends():
                    self.config.update(transcription_backend='cohere-transcribe',
                                       cohere_transcribe_model='2.0-nano',
                                       cohere_transcribe_device='cpu')
                # Save default configuration
                self.save_config()
                
        except Exception as e:
            print(f"Warning: Could not load configuration: {e}")
            print("Using default configuration")
    
    def save_config(self) -> bool:
        """Save current configuration to file (sparse: only non-default keys + $schema)"""
        temp_path = None
        try:
            sparse = {"$schema": self.SCHEMA_URL}
            for key, value in self.config.items():
                if key not in self.default_config or self.default_config[key] != value:
                    sparse[key] = value
            # Serialize beside the destination, then atomically replace it. Writing
            # directly to config.json can truncate the user's only configuration if
            # serialization, disk I/O, or the process fails partway through.
            with tempfile.NamedTemporaryFile(
                mode='w',
                encoding='utf-8',
                dir=self.config_dir,
                prefix=f'.{self.config_file.name}.',
                suffix='.tmp',
                delete=False,
            ) as f:
                temp_path = Path(f.name)
                json.dump(sparse, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_path, self.config_file)
            temp_path = None
            # Both uninstallers read this receipt, so record regardless of flavour.
            # The config is already committed; bookkeeping must not fail the save.
            try:
                try:
                    from .managed_install import record_ownership
                except ImportError:
                    from managed_install import record_ownership
                record_ownership('file', self.config_file, 'personal')
            except ImportError as exc:
                print(f'Could not record personal data ownership: {exc}')
            if self.verbose:
                print(f"Configuration saved to {self.config_file}")
            return True
        except Exception as e:
            print(f"Error: Could not save configuration: {e}")
            return False
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except Exception:
                    pass
    
    def get_setting(self, key: str, default: Any = None) -> Any:
        """Get a configuration setting with environment variable expansion applied.

        ${VAR} tokens in string values are replaced with the corresponding
        environment variable. Unset variables are left as the literal token
        (e.g. "${MY_KEY}" stays if MY_KEY is unset). Expansion always returns
        strings — callers expecting int/float/bool must cast the result themselves.
        """
        return expand_env(self.config.get(key, default))
    
    def set_setting(self, key: str, value: Any):
        """Set a configuration setting"""
        self.config[key] = value
    
    def get_all_settings(self) -> Dict[str, Any]:
        """Get all configuration settings"""
        return self.config.copy()
    
    def reset_to_defaults(self):
        """Reset configuration to default values"""
        self.config = copy.deepcopy(self.default_config)
        print("Configuration reset to defaults")
    
    def get_temp_directory(self) -> Path:
        """Get the temporary directory for audio files"""
        # Use user-writable temp directory instead of system installation directory
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        return TEMP_DIR
    
    def get_word_overrides(self) -> Dict[str, str]:
        """Get the word overrides dictionary"""
        return self.config.get('word_overrides', {}).copy()
    
    def add_word_override(self, original: str, replacement: str):
        """Add or update a word override"""
        if 'word_overrides' not in self.config:
            self.config['word_overrides'] = {}
        self.config['word_overrides'][original.lower().strip()] = replacement.strip()
    
    def remove_word_override(self, original: str):
        """Remove a word override"""
        if 'word_overrides' in self.config:
            self.config['word_overrides'].pop(original.lower().strip(), None)
    
    def clear_word_overrides(self):
        """Clear all word overrides"""
        self.config['word_overrides'] = {}

    def get_filter_filler_words(self) -> bool:
        """Check if filler word filtering is enabled"""
        return self.config.get('filter_filler_words', False)

    def set_filter_filler_words(self, enabled: bool):
        """Enable or disable filler word filtering"""
        self.config['filter_filler_words'] = bool(enabled)

    def get_filler_words(self) -> list:
        """Get the list of filler words to filter"""
        return self.config.get('filler_words', ['uh', 'um', 'er', 'ah', 'eh', 'hmm', 'hm', 'mm', 'mhm']).copy()

    def get_hallucination_markers(self) -> list:
        """Get the list of Whisper hallucination markers to filter"""
        markers = self.config.get('hallucination_markers', DEFAULT_HALLUCINATION_MARKERS)
        if not isinstance(markers, (list, tuple, set)):
            # Resolved at service startup: a malformed value must not be fatal.
            print(f"Warning: hallucination_markers must be a list, got {type(markers).__name__}; using defaults")
            return list(DEFAULT_HALLUCINATION_MARKERS)
        return list(markers)

    def add_filler_word(self, word: str):
        """Add a word to the filler words list"""
        word = word.lower().strip()
        if word:
            filler_words = self.get_filler_words()
            if word not in filler_words:
                filler_words.append(word)
                self.config['filler_words'] = filler_words

    def remove_filler_word(self, word: str):
        """Remove a word from the filler words list"""
        word = word.lower().strip()
        filler_words = self.get_filler_words()
        if word in filler_words:
            filler_words.remove(word)
            self.config['filler_words'] = filler_words

    def migrate_api_key_to_credential_manager(self) -> bool:
        """
        Migrate API key from config.json to credential manager.
        
        This function attempts to migrate existing rest_api_key from config
        to the secure credential manager. It tries to identify the provider
        from the endpoint URL or API key prefix, defaulting to 'custom' if
        identification fails.
        
        Returns:
            True if migration was performed, False if no migration was needed
        """
        # Check if migration is needed
        api_key = self.config.get('rest_api_key')
        provider_id = self.config.get('rest_api_provider')
        
        # No migration needed if:
        # - No API key in config, OR
        # - Provider already set (already migrated)
        if not api_key or provider_id:
            return False
        
        # Import here to avoid circular dependencies
        try:
            from .credential_manager import save_credential
            from .provider_registry import PROVIDERS
        except ImportError:
            from credential_manager import save_credential
            from provider_registry import PROVIDERS
        
        # Try to identify provider from endpoint URL
        endpoint_url = self.config.get('rest_endpoint_url', '')
        identified_provider = None
        
        # Check known provider endpoints
        for provider_id_check, provider_data in PROVIDERS.items():
            if provider_data.get('endpoint') == endpoint_url:
                identified_provider = provider_id_check
                break
        
        # If not identified by endpoint, try API key prefix
        if not identified_provider:
            for provider_id_check, provider_data in PROVIDERS.items():
                prefix = provider_data.get('api_key_prefix')
                if prefix and api_key.startswith(prefix):
                    identified_provider = provider_id_check
                    break
        
        # Default to 'custom' if we can't identify
        if not identified_provider:
            identified_provider = 'custom'
        
        # Save API key to credential manager
        if save_credential(identified_provider, api_key):
            # Update config: set provider, remove API key
            self.config['rest_api_provider'] = identified_provider
            self.config['rest_api_key'] = None  # Set to None instead of deleting for backward compat
            self.save_config()
            
            print(f"Migrated API key to credential manager (provider: {identified_provider})")
            
            return True
        else:
            # Failed to save credential, keep old config
            print("Warning: Failed to migrate API key to credential manager")
            return False
