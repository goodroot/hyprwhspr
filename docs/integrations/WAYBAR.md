# Waybar

Add the hyprwhspr status module to your `~/.config/waybar/config`:

```jsonc
{
    "custom/hyprwhspr": {
        "exec": "/usr/lib/hyprwhspr/config/hyprland/hyprwhspr-tray.sh watch",
        "restart-interval": 5,
        "return-type": "json",
        "exec-on-event": false,
        "format": "{}",
        "on-click": "/usr/lib/hyprwhspr/config/hyprland/hyprwhspr-tray.sh toggle",
        "on-click-right": "/usr/lib/hyprwhspr/config/hyprland/hyprwhspr-tray.sh restart",
        "tooltip": true
    }
}
```

Add CSS styling to your `~/.config/waybar/style.css`:

```css
@import "/usr/lib/hyprwhspr/config/waybar/hyprwhspr-style.css";
```

`watch` keeps one process open and prints when the status changes. Older configs that
poll `status` with an `interval` still work. To switch, change `exec`, `interval` and
`exec-on-event` as above, or run `hyprwhspr waybar install` again. Then restart Waybar.

Module click interactions:

- **Left-click**: Start/stop recording (auto-starts service if needed)
- **Right-click**: Restart Hyprwhspr service

## Or use the tray

Already run Waybar's built-in `tray` module? Skip the custom module and turn on the [tray icon](../usage/FEEDBACK.md#tray-icon) instead:

```jsonc
{
  "tray_icon_enabled": true
}
```
