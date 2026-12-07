<h1 align="center">
    hyprwhspr
</h1>

<p align="center">
    <b>Native speech-to-text for Linux</b> - System-wide dictation on Wayland and X11
</p>

<p align="center">
    Local models · Transcribe-2 ready ·Optional cloud APIs · 💝 HACK IT 💝
</p>

 <p align="center">
    <i>Supports NixOS, Arch, Debian, Ubuntu, Fedora, openSUSE and more</i>
 </p>

 <p align="center">
    <i> <a href="https://hyprwhspr.com">hyprwhspr.com</a></i>
 </p>

https://github.com/user-attachments/assets/4c223e85-2916-494f-b7b1-766ce1bdc991

---

- **Built for Linux** — Arch, Debian, Ubuntu, Fedora, openSUSE and NixOS.
- **Wayland and X11** — Hyprland, Niri, Sway, GNOME, KDE Plasma, XFCE and more.
- **Fast defaults** — Models stay loaded between recordings.
- **Offline and private** — Local transcription stays on your machine. Cloud is optional.
- **Local models** — Cohere Transcribe, Parakeet TDT V3, Orukeet, Whisper and Qwen3-ASR.
- **CPU or GPU** — Cohere Transcribe 2.0 Nano for CPU dictation; CUDA/Vulkan/NVIDIA where supported.
- **Free up GPU memory** — Unload models on demand or when idle.
- **Multilingual** — Many languages, including Qwen3-ASR for Chinese, Japanese and Korean.
- **Translation** — Translate speech to English with a compatible Whisper model.
- **REST and WebSockets** — Cloud or your own server; optional preview and experimental live typing.
- **Themed visualizer** — Match Omarchy or Noctalia, with optional status-bar controls.
- **Word overrides and prompts** — Tune vocabulary, replace words and remove fillers.
- **Five recording modes** — Toggle, push-to-talk, auto, continuous and long-form with pause and save.
- **Auto-paste** — Text in the focused app, with per-app rules and optional auto-submit.
- **Audio ducking 🦆** — Lower or pause other audio while recording.
- **Files and scripts** — Transcribe WAV or MP3 files, or send dictation through your own tools.

---

## Quick start

### Prerequisites

- **Linux** with systemd (Arch, Debian, Ubuntu, Fedora, openSUSE, NixOS etc.)
- **Python 3.11-3.15**
- **Wayland or X11 session** (GNOME, KDE Plasma, Sway, Hyprland, Niri, etc.).
- **Clipboard/window tools:**
    - `wl-clipboard` and `wtype` on Wayland
    - `xdotool` as a fallback for Sway XWayland apps like Steam and Wine
    - `python-pyperclip`, `xclip`, `xdotool`, and `xprop` on X11 (installed by the dependency script)
- **[Waybar](docs/integrations/WAYBAR.md), [Noctalia](docs/integrations/NOCTALIA.md), or [Quickshell](docs/integrations/QUICKSHELL.md)** (optional, for status bar)
- **gtk4 + PyCairo** (optional, for visualizer)
- **NVIDIA GPU** (optional, for CUDA acceleration)
- **AMD/Intel GPU / APU** (optional, for Vulkan acceleration)

### Install

#### Arch Linux

Install from the AUR:

```bash
# Stable
yay -S hyprwhspr

# Or bleeding edge
yay -S hyprwhspr-git
```

#### Ubuntu, Debian, Fedora, openSUSE

```bash
curl -fsSL https://hyprwhspr.com/install.sh | bash
```

Installs dependencies and the latest release, then walks you through setup.

<details>
<summary>Manual install</summary>

```bash
# Clone the repo
git clone https://github.com/goodroot/hyprwhspr.git
cd hyprwhspr

# Install dependencies for your distro
./scripts/install-deps.sh

# Run interactive setup
./bin/hyprwhspr setup
```

</details>

#### Nix and NixOS (beta)

Use the [Nix flake and NixOS module](docs/integrations/NIX.md) for x86_64 Linux
with Cohere Transcribe 2.0 Nano on CPU for new configurations, plus Whisper.cpp CPU.

### Setup

Choose your backend and desktop integrations. If the installer hasn't already
walked you through setup, run:

```bash
# choose your options
hyprwhspr setup

# use Cohere with automatic model selection
hyprwhspr setup auto
```

`hyprwhspr setup auto` installs Cohere Transcribe 2.0: Nano for CPU dictation, or the full model on NVIDIA with at least 6 GB of total VRAM. Smaller NVIDIA GPUs use Nano. Setup downloads the selected model; no Hugging Face token is needed. See [Cohere Transcribe](docs/backends/COHERE_TRANSCRIBE.md) for model and memory details.

Nix starts new configurations with Nano on CPU. Run `hyprwhspr config init` then `hyprwhspr model download` before first use (~0.9 GB download; ~1.8 GB CPU RAM for weights plus inference overhead). Existing configurations are preserved; explicitly edit the backend, model, and device to migrate. See [Nix setup](docs/integrations/NIX.md#first-run) for migration and the explicit full 2.0 CPU option.

### First use

Select your microphone in your desktop’s audio settings, then focus the app you want to dictate into.

1. **Log out and back in** if setup asked you to
2. **Press `Super+Alt+D`** to start recording
3. **Speak naturally**
4. **Press `Super+Alt+D`** again to transcribe
5. Text appears in the focused app

> **Recording indicator:** when enabled and its dependencies are available, supported desktops show an overlay or a status notification. Noctalia / Omarchy can match the overlay to your shell theme. See [Themed visualizer](docs/usage/FEEDBACK.md#themed-visualizer) for details.

Need help? [Create an issue](https://github.com/goodroot/hyprwhspr/issues/new/choose).

### Updating

```bash
# Arch: update via your AUR helper
yay -Syu hyprwhspr

# Installed with install.sh
hyprwhspr update
```

For an old git-clone install, re-run the installer once to move to managed releases:

```bash
curl -fsSL https://hyprwhspr.com/install.sh | bash
```

See the [installation guide](docs/MANAGED_INSTALLATION.md) for managed release
updates and recovery, or the [Nix guide](docs/integrations/NIX.md) for Nix updates.

### CLI commands

- `hyprwhspr setup` - Interactive initial setup
- `hyprwhspr update [--version VERSION]` - Update a managed release
- `hyprwhspr install status` - Inspect managed installation state
- `hyprwhspr install repair [--python PATH]` - Repair a managed installation
- `hyprwhspr config` - Manage configuration (`show` / `show --all` / `edit` / `secondary-shortcut`)
- `hyprwhspr model` - Manage models (`download` / `list` / `status` / `unload` / `reload`)
- `hyprwhspr record` - External hotkey control (`start` / `stop` / `toggle` / `cancel` / `capture` / `status` / `copy-last` / `paste-last` / `clear-last`)
- `hyprwhspr transcribe INPUT` - Transcribe a WAV or MP3 file to stdout (use `-o PATH` to write a file)
- `hyprwhspr status` - Overall status check
- `hyprwhspr validate` - Validate installation
- `hyprwhspr test` - Test microphone and transcription end-to-end
- `hyprwhspr keyboard` - List/test keyboard devices (`list` / `test`)
- `hyprwhspr waybar` / `hyprwhspr noctalia` - Manage bar integration
- `hyprwhspr mic-osd` - Enable/disable the mic OSD (`enable` / `disable` / `status`)
- `hyprwhspr systemd` - Manage systemd services
- `hyprwhspr uninstall` - Remove hyprwhspr; preserve settings, credentials and models
- `hyprwhspr uninstall --purge` - Also remove recorded personal files (`--keep-models` preserves models)

## Documentation

All of it at **[hyprwhspr.com/docs](https://hyprwhspr.com/docs/)**, or here:

- [Configuration](docs/CONFIGURATION.md) -- the config file, validation, minimal setup
- [Recording modes](docs/usage/RECORDING_MODES.md) · [Hotkeys](docs/usage/HOTKEYS.md) · [Paste](docs/usage/PASTE.md) · [Text processing](docs/usage/TEXT_PROCESSING.md) · [Feedback](docs/usage/FEEDBACK.md)
- [Backends](docs/backends/OVERVIEW.md) · [Memory](docs/backends/MEMORY.md) -- which model, and freeing it
- [Troubleshooting](docs/TROUBLESHOOTING.md)

## Getting help

- **Check logs**: `journalctl --user -u hyprwhspr.service`
- **[Troubleshooting](docs/TROUBLESHOOTING.md)** covers common issues
- **Still stuck?** [Create an issue](https://github.com/goodroot/hyprwhspr/issues/new/choose) - logs helpful!

## Contributing

Have a bug report or an idea? [Start an issue](https://github.com/goodroot/hyprwhspr/issues/new/choose) before opening a pull request so we can agree on the approach.
GitHub stars and AUR votes help others find the project, too.

### Development setup

Install the system dependencies (see the manual install above) and [configure Parakeet and its model](docs/backends/PARAKEET.md) for this example.
Stop the installed service before running your checkout: `systemctl --user stop hyprwhspr.service`.

```bash
git clone <your-fork>
cd hyprwhspr
python -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements-onnx-asr.txt
./bin/hyprwhspr
```

An activated venv inside the checkout runs both the app and CLI. Use the requirements file for your backend if you choose a different model.

## License

[MIT](LICENSE).

---

**Built with ❤️ in 🇨🇦**
