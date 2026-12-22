# Double-tap Ctrl on GNOME

Tap and release **Right Ctrl** twice within 350 ms to start dictation. Double-tap again to stop. In [long-form mode](../../docs/usage/RECORDING_MODES.md), the same gesture starts, pauses or resumes recording. Use your usual submit shortcut to transcribe the session.

This GNOME Shell extension listens for Mutter’s `locate-pointer` signal, not raw key events. Ctrl shortcuts like Ctrl+C don’t count as taps. The shortcut needs no `input` group membership. Typing permissions are unchanged.

**Trade-off:** the shortcut shares GNOME’s Locate Pointer key. The setup below turns off the pointer highlight so it won’t flash on every tap. If you rely on the highlight, use a [regular desktop shortcut](../../docs/usage/HOTKEYS.md#compositor-bindings) instead.

Tested on GNOME 51 (Fedora 45, Wayland).

## Install

1. Set `"external_bindings": true` in `~/.config/hyprwhspr/config.json` and restart hyprwhspr. Make sure GNOME Shell can find `hyprwhspr` on its `PATH`. For a source checkout, set `HYPRWHSPR` in `extension.js` to the absolute path of `bin/hyprwhspr` before installing.
2. Save the two values printed below, then select Right Ctrl (or use `Control_L` for Left Ctrl):

   ```sh
   gsettings get org.gnome.mutter locate-pointer-key
   gsettings get org.gnome.desktop.interface locate-pointer

   gsettings set org.gnome.mutter locate-pointer-key Control_R
   gsettings set org.gnome.desktop.interface locate-pointer false
   ```

3. From this directory, install the extension for your user:

   ```sh
   dir="${XDG_DATA_HOME:-$HOME/.local/share}/gnome-shell/extensions"
   mkdir -p "$dir"
   cp -r hyprwhspr-double-tap@mmatczuk "$dir/"
   ```

4. Log out and back in, then run:

   ```sh
   gnome-extensions enable hyprwhspr-double-tap@mmatczuk
   ```

## Locking the screen

GNOME disables the extension on lock. On lock or manual disable, the extension cancels a recording it started. In long-form mode it pauses instead, preserving the session. A deliberate double-tap can still stop a recording started elsewhere.

Turning off another extension can make GNOME briefly restart this one, which also ends a recording it started. Finish dictating first.

## Remove

```sh
gnome-extensions disable hyprwhspr-double-tap@mmatczuk
gnome-extensions uninstall hyprwhspr-double-tap@mmatczuk
gsettings reset org.gnome.mutter locate-pointer-key
gsettings reset org.gnome.desktop.interface locate-pointer
```

The resets restore GNOME’s defaults. If you had custom settings, use `gsettings set` with the values you saved instead. To turn the pointer highlight back on, run `gsettings set org.gnome.desktop.interface locate-pointer true`.
