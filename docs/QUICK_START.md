# Quick start

## Prerequisites

- **Linux** with systemd (Arch, Debian, Ubuntu, Fedora, openSUSE, etc.)
- **Python 3.11-3.15**
- **Wayland or X11 session** (GNOME, KDE Plasma, Sway, Hyprland, Niri, etc.).
- **Clipboard/window tools:**
    - `wl-clipboard` and `wtype` on Wayland
    - `python-pyperclip`, `xclip`, `xdotool`, and `xprop` on X11 (installed by the dependency script)
- **Waybar or Noctalia** (optional, for status bar)
- **gtk4 + PyCairo** (optional, for visualizer)
- **NVIDIA GPU** (optional, for CUDA acceleration)
- **AMD/Intel GPU / APU** (optional, for Vulkan acceleration)

## Install

### Nix and NixOS (beta)

Use the [Nix flake and NixOS module](integrations/NIX.md) for a packaged
Cohere Transcribe 2.0 Nano CPU default, with Whisper.cpp CPU also included. Nix installations use configuration and model commands
instead of the interactive installer. We'd appreciate
[issue reports](https://github.com/goodroot/hyprwhspr/issues).

### Arch Linux

On the AUR:

```bash
# Install for stable
yay -S hyprwhspr

# Or install for bleeding edge
yay -S hyprwhspr-git
```

Then run the interactive setup:

```bash
hyprwhspr setup
```

### Ubuntu, Debian, Fedora, openSUSE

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

**Setup:** pick a backend, review your preferences and choose desktop integrations. Setup asks before changing your bar or desktop shortcuts. Backend and model downloads can take several minutes. Follow the final checks and any remaining steps before trying dictation.

Want to choose everything? Answer no to recommended settings.

For Cohere Transcribe with automatic model selection and default settings:

```bash
hyprwhspr setup auto
```

`hyprwhspr setup auto` installs Cohere Transcribe 2.0: Nano for CPU dictation, or the full model on NVIDIA with at least 6 GB of total VRAM. Smaller NVIDIA GPUs use Nano. Setup downloads the selected model; no Hugging Face token is needed.

Nix starts new configurations with Nano on CPU. Run `hyprwhspr config init` then `hyprwhspr model download` before first use (~0.9 GB download; ~1.8 GB CPU RAM for weights plus inference overhead). Existing configurations are preserved; explicitly edit the backend, model, and device to migrate. See [Nix setup](integrations/NIX.md#first-run) for migration and the explicit full 2.0 CPU option.

Downloads can take several minutes. Authentication may still ask for your password.

If a step fails, setup lists the commands that finish it.

## First use

Select your microphone in your desktop’s audio settings, then focus the app you want to dictate into.

1. **Log out and back in** if setup asked you to
2. **Press `Super+Alt+D`** to start recording
3. **Speak naturally**
4. **Press `Super+Alt+D`** again to transcribe
5. Text appears in the focused app

> **Recording indicator:** when enabled and its dependencies are available, supported desktops show an overlay or a status notification. Noctalia / Omarchy can match the overlay to your shell theme. See [Themed visualizer](usage/FEEDBACK.md#themed-visualizer) for details.

Need help? [Create an issue](https://github.com/goodroot/hyprwhspr/issues/new/choose).

## Updating

```bash
# Arch: update via your AUR helper
yay -Syu hyprwhspr

# Installed with install.sh
hyprwhspr update

# Old git-clone installs: re-run the installer once to move to releases
curl -fsSL https://hyprwhspr.com/install.sh | bash

# Either way, setup is idempotent if you need to re-run it
hyprwhspr setup
```

Managed release rollout and recovery: [installation guide](MANAGED_INSTALLATION.md).
