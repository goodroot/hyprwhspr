# Nix and NixOS (beta)

Nix support is **beta**. We'd appreciate [issue reports](https://github.com/goodroot/hyprwhspr/issues)
with your NixOS/distro version, compositor, and steps to reproduce.

The flake provides an `x86_64-linux` package with **Cohere Transcribe 2.0 Nano on CPU**
as the starting model for new configurations, plus Whisper.cpp CPU,
desktop integration tools, and the GTK4 mic OSD. Qwen3-ASR is
[optional](#optional-qwen3-asr). Other backends, ARM packages, and a Home Manager
module are not included in this version.
The OSD retains its usual compositor requirements; see [desktop integration](DESKTOPS.md).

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

Create your user configuration, adjust it, then explicitly download its selected model:

```bash
hyprwhspr config init
hyprwhspr config set language en          # optional; see command line docs
hyprwhspr model download
```

`hyprwhspr config set` checks each value against the schema and changes only that
key; see [command line](../usage/CLI.md#settings). `hyprwhspr config edit` opens the
whole file; set `EDITOR` if your editor is not `nano`. Only a missing configuration gets the
new starting selection: `cohere-transcribe`, `2.0-nano`, and `cpu`. Existing
configurations are preserved, including sparse files that still resolve to
Whisper.cpp. Updating the package does not migrate your selection.

Nano downloads about 0.9 GB; on CPU, allow roughly **1.8 GB of RAM for weights
plus inference overhead**. Before first use, run `hyprwhspr model download`;
no weights are downloaded during builds, host setup, or service activation.
Interrupted downloads resume using the Hugging Face cache.

To explicitly migrate an existing configuration, set these fields (your other
settings are kept), then run `hyprwhspr model download` and restart the service:

```bash
hyprwhspr config set transcription_backend cohere-transcribe
hyprwhspr config set cohere_transcribe_model 2.0-nano
hyprwhspr config set cohere_transcribe_device cpu
```

Full Cohere 2.0 is an explicit CPU choice:
`hyprwhspr config set cohere_transcribe_model 2.0`, then download again. It needs roughly **8.6 GB of RAM for weights plus
inference overhead** (~4.3 GB download). The packaged PyTorch has no CUDA support.
For Whisper.cpp, set `transcription_backend` to `"cpu"` or `"pywhispercpp"` and
`model` to `"base"`, then run `hyprwhspr model download`. Downloading another model
by name does not change your configured selection.

Start the NixOS user service after configuration and model download:

```bash
systemctl --user start hyprwhspr
hyprwhspr systemd status
```

The module starts the service with `graphical-session.target` on later logins,
only for listed users and only when their configuration exists. Your compositor
must activate that target and import its display variables into the user service
manager. If your session does not do this, configure its startup hook to import
the variables it sets (for example `WAYLAND_DISPLAY`, `DISPLAY`,
`HYPRLAND_INSTANCE_SIGNATURE`, or `SWAYSOCK`) using
`systemctl --user import-environment`, then start the graphical session target.
See [desktop integration](DESKTOPS.md) for compositor-specific setup.

For a foreground run without the module, invoke `hyprwhspr` or `nix run .` in
your graphical session after completing the configuration and permissions setup.
The default recording shortcut is **Super+Alt+D**.

`hyprwhspr waybar install` and `hyprwhspr noctalia install` point at your profile's
`hyprwhspr-tray`, so they survive updates and garbage collection. For a Hyprland
keybinding, add `exec, hyprwhspr-tray record` to your configuration.

Configuration stays in `$XDG_CONFIG_HOME/hyprwhspr` (normally
`~/.config/hyprwhspr`). Whisper models stay in
`$XDG_DATA_HOME/pywhispercpp/models` (normally `~/.local/share/pywhispercpp/models`).
Cohere weights use the Hugging Face cache (`HF_HUB_CACHE`, otherwise
`$HF_HOME/hub`, normally `~/.cache/huggingface/hub`). Models, credentials, and
user settings are never placed in the Nix store. Downloads reuse the packaged
Python environment; there is no separate Cohere venv. Missing weights call for
`hyprwhspr model download`; missing or outdated dependencies call for rebuilding
the Nix package.

## Optional qwen3-asr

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
```

These checks build the native CPU extension, import the Cohere V2 model and
processor, verify CPU-only PyTorch and new configuration values, exercise model
listing/status without weights, verify packaged dependencies and OSD
library discovery, exercise configuration commands without a user venv, and
validate the NixOS service and permissions. They do not download models, capture
audio, or start a desktop service. Live transcription, paste, and OSD behavior
still require testing in a NixOS desktop session.
