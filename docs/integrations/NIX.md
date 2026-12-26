# Nix and NixOS

The flake provides an `x86_64-linux` package and a NixOS module. New
configurations start with **Cohere Transcribe 2.0 Nano on CPU**; Whisper.cpp CPU,
desktop integration tools, and the GTK4 mic OSD are included.
[NVIDIA GPU support](#optional-nvidia-gpu) and [Qwen3-ASR](#optional-qwen3-asr)
are optional. Other backends, ARM packages, and a Home Manager
module are not included yet. The OSD keeps its usual compositor requirements; see
[desktop integration](DESKTOPS.md).

In daily use on NixOS unstable with the Umbriel compositor and Noctalia shell:
the module and its permissions, the service at login, both Cohere models on CPU,
paste, the mic OSD, and the Noctalia integration. [Issue reports](https://github.com/goodroot/hyprwhspr/issues)
are welcome; include your NixOS version, compositor, and steps to reproduce.

## Build or install the package

Enable Nix's `nix-command` and `flakes` experimental features. From a checkout:

```bash
nix build
nix run . -- --help
```

Or install into a Nix profile:

```bash
nix profile install github:goodroot/hyprwhspr
```

The package supplies Python and its dependencies. It does not create a virtual
environment, install models at build time, or configure the host's audio server.
On other Linux distributions, the host provides the desktop session, audio
server, and input-device permissions; `hyprwhspr systemd install` writes a user
service that runs the profile's `hyprwhspr`. On NixOS, the module below manages
both.

## NixOS module

Add the flake input and import its module in your existing NixOS configuration:

```nix
{
  inputs.hyprwhspr.url = "github:goodroot/hyprwhspr";

  outputs = { nixpkgs, hyprwhspr, ... }: {
    nixosConfigurations.desktop = nixpkgs.lib.nixosSystem {
      system = "x86_64-linux";
      modules = [
        ./configuration.nix
        hyprwhspr.nixosModules.default
        {
          services.hyprwhspr = {
            enable = true;
            users = [ "alice" ];
          };
        }
      ];
    };
  };
}
```

Replace `desktop` and `alice` with your host and an existing user declared in
`users.users`. The module adds those users to the `input` group, loads `uinput`,
and declares its permission rule. Input-group membership allows reading input
devices and injecting keystrokes; list only users who should have that access.
Rebuild NixOS and log out and back in for the group change to apply.

`services.hyprwhspr.package` can override the default flake package. The module
does not enable PipeWire, replace your compositor, or start a separate ydotool
service: hyprwhspr manages its own private ydotoold process.

## First run

After the module is enabled and you have logged back in:

```bash
hyprwhspr config init                       # starts with Cohere 2.0 Nano on CPU
hyprwhspr config set language en            # optional; null means auto-detect
hyprwhspr model download                    # ~0.9 GB, once
systemctl --user start hyprwhspr
```

Press **Super+Alt+D** to dictate. To change it:
`hyprwhspr config set primary_shortcut SUPER+D`, then `hyprwhspr systemd restart`.

`hyprwhspr config set` checks each value against the schema and changes only that
key; see [command line](../usage/CLI.md#settings). `hyprwhspr config edit` opens the
whole file (set `EDITOR` if yours is not `nano`). `hyprwhspr systemd status` shows the
service.

On later logins the module starts the service with `graphical-session.target`,
for listed users whose configuration exists. Your compositor must activate that
target and import its display variables into the user service manager. If it
does not, have its startup hook run `systemctl --user import-environment` for the
variables it sets (for example `WAYLAND_DISPLAY`, `DISPLAY`,
`HYPRLAND_INSTANCE_SIGNATURE`, or `SWAYSOCK`), then start the target. See
[desktop integration](DESKTOPS.md) for compositor-specific setup.

Without the module, run `hyprwhspr` or `nix run .` in your graphical session once
configuration and permissions are in place.

## Models

Only a missing configuration gets the Nano starting selection. Existing
configurations are kept as they are, including sparse files that still resolve
to Whisper.cpp, and package updates never change your selection. No weights are
downloaded during builds, host setup, or service activation; interrupted
downloads resume from the Hugging Face cache.

Nano downloads about 0.9 GB; allow roughly **3.4 GB of RAM** in use.
To move an existing configuration to Nano:

```bash
hyprwhspr config set transcription_backend cohere-transcribe
hyprwhspr config set cohere_transcribe_model 2.0-nano
hyprwhspr config set cohere_transcribe_device cpu
hyprwhspr model download
hyprwhspr systemd restart
```

Full Cohere 2.0 is an explicit CPU choice: about 4.3 GB to download and roughly
**13 GB of RAM** in use. For GPU use, see [NVIDIA GPU](#optional-nvidia-gpu).

```bash
hyprwhspr config set cohere_transcribe_model 2.0
hyprwhspr model download
```

For Whisper.cpp:

```bash
hyprwhspr config set transcription_backend cpu
hyprwhspr config set model base
hyprwhspr model download
```

Restart the service after any change. `hyprwhspr model download NAME` fetches
another model without changing your selection.

## Desktop integration

`hyprwhspr waybar install` and `hyprwhspr noctalia install` point at your profile's
`hyprwhspr-tray`, so they survive updates and garbage collection. For a Hyprland
keybinding, add `exec, hyprwhspr-tray record` to your configuration.

Home Manager will not replace a file it did not create. If another tool already
wrote a config you now declare (Noctalia's `kitty.conf`, say), move it aside
before switching.

## Where files live

Configuration: `$XDG_CONFIG_HOME/hyprwhspr` (normally `~/.config/hyprwhspr`).
Whisper models: `$XDG_DATA_HOME/pywhispercpp/models` (normally
`~/.local/share/pywhispercpp/models`). Cohere weights: the Hugging Face cache
(`HF_HUB_CACHE`, otherwise `$HF_HOME/hub`, normally `~/.cache/huggingface/hub`).

Models, credentials, and settings never go in the Nix store. Downloads use the
packaged Python; there is no separate venv. Missing weights call for
`hyprwhspr model download`; missing or outdated dependencies call for a rebuild.

## Optional NVIDIA GPU

Run Cohere on an NVIDIA GPU with the module:

```nix
services.hyprwhspr.cudaSupport = true;
```

Without the module, build `packages.x86_64-linux.hyprwhspr-cuda`. This adds about
9 GB of unfree NVIDIA libraries and needs a working driver. With the module, the
rebuild warns if `services.xserver.videoDrivers` lacks `"nvidia"`. If the first
build runs short of memory, add `--max-jobs 2`.

Rebuild, then let an existing configuration use the GPU:

```bash
hyprwhspr config set cohere_transcribe_device auto
hyprwhspr config set cohere_transcribe_model auto
hyprwhspr model download
hyprwhspr systemd restart
```

To weigh Nano against 2.0, see [which to choose](../backends/COHERE_TRANSCRIBE.md#which-to-choose).

## Optional Qwen3-ASR

Both standard and Qwen-enabled packages include Cohere and Whisper.cpp CPU.
Add Qwen3-ASR with the module:

```nix
services.hyprwhspr.extraBackends = [ "qwen3-asr" ];
```

Without the module, build `packages.x86_64-linux.hyprwhspr-qwen`.

Rebuild, select the backend, then fetch a model:

```bash
hyprwhspr config set transcription_backend qwen3-asr
hyprwhspr model download 1.7b-q8_0
```

`qwen3_asr_device` stays `auto`: Vulkan with a GPU, CPU without.

## Updates, removal, and migration

Nix owns the application, Python dependencies, and declarative service.
`hyprwhspr setup`, `update`, `uninstall`, backend repair/reset, and state reset
explain the Nix workflow instead of changing the installation; on NixOS, so do
service install/enable/disable. Configuration, model commands, recording,
transcription, service status/restart, and `hyprwhspr install status` remain
available. Model downloads are refused for a backend the package does not
include, and the service reports it at start.

For a NixOS installation, update the `hyprwhspr` input in your system flake and
rebuild. Disable `services.hyprwhspr.enable` and rebuild to remove the module's
service and permission declarations. For a profile installation, use
`nix profile list` to find its name, then `nix profile upgrade NAME` or
`nix profile remove NAME`. User configuration and models remain intact.

When migrating, stop the previous hyprwhspr service first. Inspect
`systemctl --user cat hyprwhspr` and move aside any old user-owned
`~/.config/systemd/user/hyprwhspr.service` and related overrides before enabling
the NixOS module: user units take precedence over the declarative unit. Reload
the user service manager after moving them. Check `command -v hyprwhspr` to
ensure an old launcher is not shadowing the Nix package. Migration does not
automatically remove your previous installation or rewrite backend settings.

## Development checks

```bash
nix flake check --no-update-lock-file
nix build --no-update-lock-file --no-link
nix build .#hyprwhspr-qwen --no-update-lock-file --no-link
nix build .#hyprwhspr-cuda --no-update-lock-file --no-link   # large; not in CI
```

These checks build the native CPU extension, import the Cohere V2 model and
processor, verify that the default package's PyTorch is CPU-only, check new
configuration values, exercise model listing/status without weights, verify
packaged dependencies and OSD library discovery, exercise configuration
commands without a user venv, and validate the NixOS service and permissions.
They do not download models, capture audio, or start a desktop service;
transcription, paste, and the OSD need a live NixOS desktop session.
