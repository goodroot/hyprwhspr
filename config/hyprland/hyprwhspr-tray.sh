#!/bin/bash

# hyprwhspr waybar tray

# Find system Python, avoiding mise/pyenv/asdf managed versions
# This ensures we use /usr/bin/python3 even if mise has hijacked PATH
get_system_python() {
    local system_path="/usr/bin:/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/sbin"
    local py
    py="$(PATH="$system_path" command -v python3 2>/dev/null)" && [ -x "$py" ] && { echo "$py"; return 0; }
    py="$(PATH="$system_path" command -v python 2>/dev/null)" && [ -x "$py" ] && { echo "$py"; return 0; }
    return 1
}
SYSTEM_PYTHON="$(get_system_python)" || SYSTEM_PYTHON="python3"

# Detect PACKAGE_ROOT dynamically
if [ -n "${HYPRWHSPR_ROOT:-}" ]; then
    PACKAGE_ROOT="$HYPRWHSPR_ROOT"
elif [ -f "${BASH_SOURCE[0]}" ]; then
    # Try to detect from script location
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    if [ -f "$SCRIPT_DIR/../../bin/hyprwhspr" ]; then
        PACKAGE_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
    else
        PACKAGE_ROOT="/usr/lib/hyprwhspr"
    fi
else
    PACKAGE_ROOT="/usr/lib/hyprwhspr"
fi

ICON_PATH="$PACKAGE_ROOT/share/assets/hyprwhspr.png"

# Transient signal files live in the runtime dir (matches lib/src/paths.py,
# including tempfile.gettempdir()'s TMPDIR/TEMP/TMP fallback order)
if [ -n "${XDG_RUNTIME_DIR:-}" ]; then
    RUNTIME_DIR="$XDG_RUNTIME_DIR/hyprwhspr"
else
    RUNTIME_DIR="${TMPDIR:-${TEMP:-${TMP:-/tmp}}}/hyprwhspr-$(id -u)"
fi
mkdir -p -m 700 "$RUNTIME_DIR"

# Builtin clock (bash 5): Waybar runs `status` every second, so no date forks
_date_ms(){
    if [[ -n "${EPOCHREALTIME:-}" ]]; then local t="${EPOCHREALTIME/[.,]/}"; echo "${t:0:13}"
    else date +%s%3N 2>/dev/null || date +%s; fi
}
_epoch(){ echo "${EPOCHSECONDS:-$(date +%s)}"; }

# Non-login shell: -l sourcing profiles can blow the timeout
try() { timeout 0.5s bash -c "$*" 2>/dev/null; }

ERR_THRESHOLD=2
# Debounce errors: a lone slow/timed-out tick shouldn't flip the tray
stabilize() {
    local cand="$1" f="$RUNTIME_DIR/tray_state" last streak
    read -r last streak 2>/dev/null < "$f" || { last=ready; streak=0; }
    if [[ "$cand" == error:* ]]; then
        streak=$((streak + 1))
        (( streak >= ERR_THRESHOLD )) && last="$cand"
    else
        last="$cand"; streak=0
    fi
    printf '%s %s\n' "$last" "$streak" > "$f"
    printf '%s' "$last"
}

# Function to check if hyprwhspr is running
is_hyprwhspr_running() {
    [[ -n "${_SVC_ACTIVE:-}" ]] && { [[ "$_SVC_ACTIVE" == 1 ]]; return; }
    systemctl --user is-active --quiet hyprwhspr.service
}

# One probe per status tick. get_current_state and mic_tooltip_line run in
# $(...) subshells that inherit these, so each check reuses one systemctl and
# two pactl calls instead of repeating them (~60 processes a tick before).
probe_once() {
    if systemctl --user is-active --quiet hyprwhspr.service; then _SVC_ACTIVE=1; else _SVC_ACTIVE=0; fi
    _SOURCES="$(try 'pactl list short sources')"
    _DEFAULT_SRC="$(try 'pactl get-default-source')"
    _PROBED=1
}

pactl_sources() {
    if [[ -n "${_PROBED:-}" ]]; then printf '%s' "$_SOURCES"; else try 'pactl list short sources'; fi
}

pactl_default_source() {
    if [[ -n "${_PROBED:-}" ]]; then printf '%s' "$_DEFAULT_SRC"; else try 'pactl get-default-source'; fi
}

# True when `pactl list short sources` output has a real input, i.e. a
# source whose name doesn't end in .monitor (an output's loopback)
has_input_source() {
    local _id name _rest
    while read -r _id name _rest; do
        [[ -n "$name" && "$name" != *.monitor ]] && return 0
    done <<<"$1"
    return 1
}

# Note: hyprwhspr runs a *private* ydotoold child from the app itself (no shared
# daemon, no systemd unit), so the tray no longer starts or monitors ydotoold.

# Function to check PipeWire health comprehensively
# Uses retry logic to handle startup timing issues (PipeWire may take a moment to initialize)
is_pipewire_ok() {
    # A probe that already listed inputs proves pactl answers
    [[ -n "${_PROBED:-}" ]] && has_input_source "$_SOURCES" && return 0

    local retries=3
    local delay=0.1  # 100ms between retries
    
    # Retry loop to handle startup timing
    for ((i = 1; i <= retries; i++)); do
        # pactl answers and lists a real input (not an output's .monitor)
        if timeout 0.2s pactl info >/dev/null 2>&1 \
            && has_input_source "$(pactl list short sources 2>/dev/null)"; then
            return 0
        fi
        
        # If not last retry, wait before trying again
        if [[ $i -lt $retries ]]; then
            sleep "$delay"
        fi
    done
    
    # All retries failed
    return 1
}

# Model check starts one or two Python interpreters. Cache a pass for 60 s per
# config file, dropped early when it changes; a failure is rechecked each tick.
# Deleting a model without touching the config shows up within that minute.
model_exists() {
    local cfg="${XDG_CONFIG_HOME:-$HOME/.config}/hyprwhspr/config.json"
    local ok="$RUNTIME_DIR/tray_model_ok" at path
    if [[ -f "$ok" && ! "$cfg" -nt "$ok" ]] && IFS=$'\t' read -r at path 2>/dev/null < "$ok" \
        && [[ "$path" == "$cfg" ]] && (( $(_epoch) - at < 60 )); then
        return 0
    fi
    model_exists_uncached || return 1
    printf '%s\t%s\n' "$(_epoch)" "$cfg" > "$ok" 2>/dev/null
    return 0
}

model_exists_uncached() {
    local cfg="${XDG_CONFIG_HOME:-$HOME/.config}/hyprwhspr/config.json"
    [[ -f "$cfg" ]] || return 0

    # One interpreter start reads both keys
    local backend model_path
    IFS=$'\t' read -r backend model_path < <("$SYSTEM_PYTHON" - <<'PY' "$cfg" 2>/dev/null
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
try:
    data = json.loads(path.read_text())
    backend = data.get("transcription_backend", "pywhispercpp")
    # Backward compatibility
    if backend == "local":
        backend = "pywhispercpp"
    elif backend == "remote":
        backend = "rest-api"
    print(f"{backend}\t{data.get('model', '')}")
except Exception:
    print("pywhispercpp\t")
PY
    )

    backend="${backend:-pywhispercpp}"

    # Remote backends don't require a local model file
    if [[ "$backend" == "rest-api" ]] || [[ "$backend" == "realtime-ws" ]]; then
        return 0
    fi

    # Check onnx-asr availability (lightweight, non-blocking)
    if [[ "$backend" == "onnx-asr" ]]; then
        local venv_python="${HYPRWHSPR_BACKEND_ENV:-${XDG_DATA_HOME:-$HOME/.local/share}/hyprwhspr/venv}/bin/python"
        # Fast timeout check - verify onnx_asr is importable
        # Uses absolute path to venv Python (resilient to MISE/PATH issues)
        if [[ -f "$venv_python" ]]; then
            # find_spec avoids importing the heavy ASR stack (~250ms+ under load)
            if timeout 3s "$venv_python" -c 'import importlib.util,sys; sys.exit(0 if importlib.util.find_spec("onnx_asr") else 1)' >/dev/null 2>&1; then
                return 0
            fi
        fi
        # If venv doesn't exist or import fails, return failure
        return 1
    fi

    # faster-whisper uses the HuggingFace cache, not the pywhispercpp models dir
    if [[ "$backend" == "faster-whisper" ]]; then
        local venv_python="${HYPRWHSPR_BACKEND_ENV:-${XDG_DATA_HOME:-$HOME/.local/share}/hyprwhspr/venv}/bin/python"
        if [[ -f "$venv_python" ]] && timeout 3s "$venv_python" -c 'import importlib.util,sys; sys.exit(0 if importlib.util.find_spec("faster_whisper") else 1)' >/dev/null 2>&1; then
            return 0
        fi
        return 1
    fi

    # qwen3-asr runs a llama.cpp sidecar: check the binary, not a venv import
    # or the pywhispercpp models dir.
    if [[ "$backend" == "qwen3-asr" ]]; then
        local runtime_root="${HYPRWHSPR_QWEN3_ASR_RUNTIME:-${XDG_DATA_HOME:-$HOME/.local/share}/hyprwhspr/runtime/llama-cpp}"
        local server
        if [[ -n "${HYPRWHSPR_QWEN3_ASR_RUNTIME:-}" ]]; then
            for server in "$runtime_root"/*/bin/llama-server; do
                [[ -x "$server" ]] && return 0
            done
            return 1
        fi
        for server in "$runtime_root"/*/*/llama-server; do
            [[ -x "$server" ]] && return 0
        done
        return 1
    fi

    # model_path was read alongside the backend above
    [[ -n "$model_path" ]] || return 0  # use defaults; skip
    
    # If it's a short name like "base.en", resolve to pywhispercpp full path
    if [[ "$model_path" != /* ]]; then
        # Check for both multilingual and English-only versions (like pywhispercpp does)
        local models_dir="${XDG_DATA_HOME:-$HOME/.local/share}/pywhispercpp/models"
        local multilingual="${models_dir}/ggml-${model_path}.bin"
        local english_only="${models_dir}/ggml-${model_path}.en.bin"
        
        # Return success if either version exists
        [[ -f "$multilingual" ]] && return 0
        [[ -f "$english_only" ]] && return 0
        return 1
    fi
    
    [[ -f "$model_path" ]] || return 1
}

# Microphone detection functions (clean, fast, reliable)
mic_present() {
    # prefer Pulse/PipeWire view; fall back to ALSA card list
    has_input_source "$(pactl_sources)" && return 0
    [[ -n "$(try 'arecord -l | grep -E ^card')" ]] && return 0
    return 1
}

mic_accessible() {
    local default_source
    default_source="$(pactl_default_source)"
    [[ -n "$default_source" ]] || return 1

    [[ -d /dev/snd ]] || return 1

    # Don't treat monitor sources as a microphone
    [[ "$default_source" == *.monitor ]] && return 1

    # Default source must exist (stale default is a real failure)
    local _id name _rest
    while read -r _id name _rest; do
        [[ "$name" == "$default_source" ]] && return 0
    done <<<"$(pactl_sources)"
    return 1
}

mic_recording_now() {
    # Only consider it recording if hyprwhspr service is active AND actually recording
    if ! is_hyprwhspr_running; then
        return 1
    fi
    
    # Check recording status file written by hyprwhspr
    local status_file="$RUNTIME_DIR/recording_status"
    if [[ ! -f "$status_file" ]]; then
        # No recording status file means hyprwhspr is not recording
        return 1
    fi
    
    local status
    status=$(cat "$status_file" 2>/dev/null)
    if [[ "$status" != "true" ]]; then
        return 1
    fi
    
    # Verify recording is actually active by checking audio_level file staleness
    # If recording is active, audio_level should be updated regularly (every ~100ms)
    # If the file is stale (>2 seconds old), recording likely stopped/crashed
    local level_file="$RUNTIME_DIR/audio_level"
    if [[ -f "$level_file" ]]; then
        # Check file modification time (seconds since epoch)
        local file_age
        file_age=$(($(_epoch) - $(stat -c %Y "$level_file" 2>/dev/null || echo 0)))
        
        # If audio_level file is stale (>2 seconds), recording is not actually happening
        if [[ $file_age -gt 2 ]]; then
            # Stale file - recording status file is likely left over from a crash
            return 1
        fi
    else
        # No audio_level file - if recording was active, this file should exist
        # But give it a grace period (maybe recording just started)
        # Check if recording_status file is very recent (<1 second)
        local status_age
        status_age=$(($(_epoch) - $(stat -c %Y "$status_file" 2>/dev/null || echo 0)))
        if [[ $status_age -gt 1 ]]; then
            # Status file exists but no audio_level file and status is >1s old
            # This suggests recording never actually started or crashed immediately
            return 1
        fi
    fi
    
    # All checks passed - recording is active
    return 0
}

# Sample spec rarely changes: a full `pactl list sources` per tick is waste,
# so the label is cached for 30 s per default source.
mic_fidelity_label() {
    local f="$RUNTIME_DIR/tray_fidelity" def="$(pactl_default_source)" at src label
    if IFS=$'\t' read -r at src label 2>/dev/null < "$f" \
        && [[ "$src" == "$def" ]] && (( $(_epoch) - at < 30 )); then
        printf '%s\n' "$label"; return
    fi
    label="$(mic_fidelity_label_uncached "$def")"
    # An empty label may be a timed-out pactl: retry next tick, don't pin it
    [[ -n "$label" ]] && printf '%s\t%s\t%s\n' "$(_epoch)" "$def" "$label" > "$f" 2>/dev/null
    printf '%s\n' "$label"
}

mic_fidelity_label_uncached() {
    local def="$1" spec rate ch fmt
    [[ -n "$def" ]] || def='@DEFAULT_SOURCE@'
    spec="$(try "pactl list sources | awk -v D=\"$def\" '
        /^[[:space:]]*Name:/{name=\$2}
        /^[[:space:]]*Sample Specification:/{spec=\$3\" \"\$4\" \"\$5}
        name==D && spec{print spec; exit}'")"
    # spec looks like: s16le 2ch 48000Hz
    fmt=$(awk '{print $1}' <<<"$spec")
    ch=$(awk '{print $2}' <<<"$spec" | tr -dc '0-9')
    rate=$(awk '{print $3}' <<<"$spec" | tr -dc '0-9')

    # super simple heuristic:
    # ≥48k and (24/32-bit OR plain 16-bit) → "hi-fi"; else "standard"
    if [[ -n "$rate" && $rate -ge 48000 ]]; then
        echo "hi-fi ($spec)"
    else
        [[ -n "$spec" ]] && echo "standard ($spec)" || echo ""
    fi
}

mic_tooltip_line() {
    local bits=()
    mic_present     && bits+=("present") || bits+=("not present")
    mic_accessible  && bits+=("access:ok") || bits+=("access:denied")
    mic_recording_now && bits+=("recording") || bits+=("idle")
    local fid; fid="$(mic_fidelity_label)"
    [[ -n "$fid" ]] && bits+=("$fid")
    echo "Mic: ${bits[*]}"
}

# Function to check if we can actually start recording
can_start_recording() {
    mic_present && mic_accessible
}


# Function to check if hyprwhspr is currently recording
is_hyprwhspr_recording() {
    # Check if hyprwhspr is running
    if ! is_hyprwhspr_running; then
        return 1
    fi
    
    # Use clean mic detection instead of heavy process scanning
    mic_recording_now
}



# Click results obey the same level as service alerts, even while it is stopped.
notification_enabled() {
    local cfg="${XDG_CONFIG_HOME:-$HOME/.config}/hyprwhspr/config.json"
    "$SYSTEM_PYTHON" - "$cfg" <<'PYCONFIG'
import json, sys
try:
    with open(sys.argv[1]) as source:
        level = json.load(source).get("notification_level", "all")
except (OSError, ValueError, AttributeError):
    level = "all"
sys.exit(1 if level == "off" else 0)
PYCONFIG
}

service_action() {
    local action="$1" success="$2" urgency="${3:-normal}"
    if systemctl --user "$action" hyprwhspr.service; then
        if [[ -n "$success" ]]; then
            show_notification "hyprwhspr" "$success" "$urgency"
        fi
    else
        show_notification "hyprwhspr" "Service $action failed — check: journalctl --user -u hyprwhspr.service" "critical"
        return 1
    fi
}

# Function to show notification
show_notification() {
    local title="$1"
    local message="$2"
    local urgency="${3:-normal}"

    notification_enabled || return 0
    command -v notify-send &> /dev/null || command -v gdbus &> /dev/null || return

    if [[ "$urgency" == "critical" ]]; then
        # Real error: persist in the notification center, never expire.
        if command -v notify-send &> /dev/null; then
            notify-send -i "$ICON_PATH" -u critical -t 0 "$title" "$message"
        elif command -v gdbus &> /dev/null; then
            gdbus call --session --dest org.freedesktop.Notifications \
              --object-path /org/freedesktop/Notifications \
              --method org.freedesktop.Notifications.Notify \
              hyprwhspr 0 "$ICON_PATH" "$title" "$message" "[]" \
              "{'urgency': <byte 2>}" 0 > /dev/null 2>&1
        fi
        return
    fi

    # Informational/status: transient hint (honored by mako/dunst/swaync) plus
    # an explicit close after a few seconds. GNOME keeps even transient
    # notifications in its list, so we capture the id and close it; on daemons
    # that already dropped it the close is a harmless no-op.
    local nid
    if command -v notify-send &> /dev/null; then
        nid=$(notify-send -p -i "$ICON_PATH" -u "$urgency" -t 5000 \
            -h boolean:transient:true "$title" "$message")
    fi
    if [[ -z "$nid" ]] && command -v gdbus &> /dev/null; then
        local urgency_byte=1
        [[ "$urgency" == "low" ]] && urgency_byte=0
        nid=$(gdbus call --session --dest org.freedesktop.Notifications \
            --object-path /org/freedesktop/Notifications \
            --method org.freedesktop.Notifications.Notify \
            hyprwhspr 0 "$ICON_PATH" "$title" "$message" "[]" \
            "{'urgency': <byte $urgency_byte>, 'transient': <true>}" 5000 \
            2>/dev/null | sed -E 's/.*uint32 ([0-9]+).*/\1/')
    fi
    if [[ -n "$nid" ]] && command -v gdbus &> /dev/null; then
        ( sleep 5
          gdbus call --session --dest org.freedesktop.Notifications \
            --object-path /org/freedesktop/Notifications \
            --method org.freedesktop.Notifications.CloseNotification "$nid" \
            > /dev/null 2>&1 ) &
    fi
}

# Act on a recovery result from the service. The service announces recovery
# itself, with or without this script; nothing is notified from here.
check_recovery_result() {
    local result_file="$RUNTIME_DIR/recovery_result"
    local notification_lock_dir="$RUNTIME_DIR/.recovery_notification_lock"
    local notification_lock_file="${notification_lock_dir}/lock"

    if [[ ! -f "$result_file" ]]; then
        return 0
    fi

    local result
    result=$(cat "$result_file" 2>/dev/null)

    if [[ -z "$result" ]]; then
        return 0
    fi

    # Parse result format: status:reason:timestamp
    local status="${result%%:*}"
    local rest="${result#*:}"
    local reason="${rest%%:*}"
    local timestamp="${rest#*:}"

    # Check if result is fresh (within last 10 seconds)
    local current_time=$(date +%s)
    local result_age=$((current_time - timestamp))

    # Only process recent results
    if [[ $result_age -gt 10 ]]; then
        # Stale result, remove it
        rm -f "$result_file" 2>/dev/null
        # Clean up stale lock directory
        [[ -d "$notification_lock_dir" ]] && rmdir "$notification_lock_dir" 2>/dev/null
        return 0
    fi

    # Atomic check-and-set using directory creation
    # Directory creation is atomic - only one process can succeed
    local result_key="${status}:${reason}"
    local should_show=false
    
    # Try to create lock directory atomically
    if mkdir "$notification_lock_dir" 2>/dev/null; then
        # We successfully created the lock - we're the first to process this
        should_show=true
        # Write metadata to lock file inside the directory
        echo "${current_time}:${status}:${reason}" > "$notification_lock_file" 2>/dev/null
    else
        # Lock directory already exists - check if it's for the same result
        if [[ -f "$notification_lock_file" ]]; then
            local lock_content
            lock_content=$(cat "$notification_lock_file" 2>/dev/null)
            if [[ -n "$lock_content" ]]; then
                # Parse lock file format: timestamp:status:reason
                local lock_timestamp="${lock_content%%:*}"
                local lock_rest="${lock_content#*:}"
                local lock_status="${lock_rest%%:*}"
                local lock_reason="${lock_rest#*:}"
                local lock_key="${lock_status}:${lock_reason}"
                
                if [[ -n "$lock_timestamp" ]]; then
                    local lock_age=$((current_time - lock_timestamp))
                    # If same result and within 60 seconds, suppress notification
                    if [[ "$lock_key" == "$result_key" && $lock_age -lt 60 ]]; then
                        should_show=false
                    else
                        # Different result or stale lock (>60s) - clean up and allow notification
                        rm -rf "$notification_lock_dir" 2>/dev/null
                        # Retry creating lock (but only once to avoid infinite loop)
                        if mkdir "$notification_lock_dir" 2>/dev/null; then
                            should_show=true
                            echo "${current_time}:${status}:${reason}" > "$notification_lock_file" 2>/dev/null
                        fi
                    fi
                else
                    # Invalid lock timestamp - clean up stale lock
                    rm -rf "$notification_lock_dir" 2>/dev/null
                    if mkdir "$notification_lock_dir" 2>/dev/null; then
                        should_show=true
                        echo "${current_time}:${status}:${reason}" > "$notification_lock_file" 2>/dev/null
                    fi
                fi
            else
                # Lock file missing but directory exists - clean up stale lock
                rmdir "$notification_lock_dir" 2>/dev/null
                # Retry once
                if mkdir "$notification_lock_dir" 2>/dev/null; then
                    should_show=true
                    echo "${current_time}:${status}:${reason}" > "$notification_lock_file" 2>/dev/null
                fi
            fi
        else
            # Directory exists but no lock file - clean up and retry
            rmdir "$notification_lock_dir" 2>/dev/null
            if mkdir "$notification_lock_dir" 2>/dev/null; then
                should_show=true
                echo "${current_time}:${status}:${reason}" > "$notification_lock_file" 2>/dev/null
            fi
        fi
    fi

    if [[ "$should_show" == "true" && "$status" == "success" ]]; then
        if [[ "$reason" == "hotplug" ]]; then
            # Auto-restart service after hotplug to ensure clean state
            # Only restart if not currently recording (avoid interrupting user)
            sleep 1.5  # Let device enumeration fully settle
            if ! is_hyprwhspr_recording; then
                echo "Auto-restarting service after mic reconnection..." >&2
                systemctl --user restart hyprwhspr.service
            else
                echo "Skipping auto-restart (recording in progress)" >&2
            fi
        fi

        # Clear any cached error states after successful recovery
        # Give device enumeration a moment to settle before next status check
        sleep 0.5
    fi

    # Keep result file for short grace period; stale results are cleared above
    # Lock directory will be cleaned up when stale (age > 60s) or on next check
}

# Function to toggle hyprwhspr
toggle_hyprwhspr() {
    if is_hyprwhspr_running; then
        echo "Stopping hyprwhspr..." >&2
        service_action "stop" "Stopped" "low"
    else
        if can_start_recording; then
            echo "Starting hyprwhspr..." >&2
            service_action "start" "Started" "normal"
        else
            echo "Cannot start hyprwhspr - no microphone available" >&2
            show_notification "hyprwhspr" "No microphone available" "critical"
            return 1
        fi
    fi
}

# Function to control recording (start/stop)
control_recording() {
    local control_file="$RUNTIME_DIR/recording_control"

    # Check if currently recording
    if is_hyprwhspr_recording; then
        # Stop recording
        echo "stop" > "$control_file"
        # No notification - Waybar icon change provides visual feedback
    else
        # Start recording - ensure service is running first
        if ! is_hyprwhspr_running; then
            if can_start_recording; then
                echo "Starting hyprwhspr service..." >&2
                service_action "start" "" || return 1
                # Wait a moment for service to initialize
                sleep 0.5
            else
                show_notification "hyprwhspr" "No microphone available" "critical"
                return 1
            fi
        fi

        # Write start command to control file
        echo "start" > "$control_file"
        # No notification - Waybar icon change provides visual feedback
    fi
}

# Function to emit JSON output for waybar with granular error classes
emit_json() {
    local state="$1" reason="${2:-}" custom_tooltip="${3:-}"
    local icon text tooltip class="$state"
    
    case "$state" in
        "recording")
            icon=""
            text="$icon"
            tooltip="hyprwhspr: Currently recording\n\nLeft-click: Stop recording\nRight-click: Restart service"
            ;;
        "error")
            icon="󰆉"
            text="$icon ERR"
            case "$reason" in
                mic_unavailable)
                    tooltip="hyprwhspr: Microphone not available\n\nMicrophone hardware is present but cannot capture audio.\nThis often happens after suspend/resume or boot.\n\nPlease unplug and replug your USB microphone.\n\nLeft-click: Start recording\nRight-click: Restart service"
                    ;;
                model_failed)
                    local detail
                    detail=$(head -c 300 "$RUNTIME_DIR/model_failed" 2>/dev/null | tr -d '"\\')
                    tooltip="hyprwhspr: Model failed to load\n\n${detail:-See: journalctl --user -u hyprwhspr}\n\nLeft-click: Retry\nRight-click: Restart service"
                    ;;
                mic_no_audio)
                    tooltip="hyprwhspr: Recording but no audio input\n\nRecording is active but microphone is not providing audio.\nThis indicates the mic needs to be reconnected.\n\nPlease unplug and replug your USB microphone.\n\nLeft-click: Start recording\nRight-click: Restart service"
                    ;;
                *)
            tooltip="hyprwhspr: Issue detected${reason:+ ($reason)}\n\nLeft-click: Start recording\nRight-click: Restart service"
;;
            esac
            class="error"
            ;;
        "ready")
            icon=""
            text="$icon"
            tooltip="hyprwhspr: Ready to record\n\nLeft-click: Start recording\nRight-click: Restart service"
            ;;
        "unloaded")
            icon="󰒲"
            text="$icon"
            tooltip="hyprwhspr: Model unloaded — GPU resources freed\n\nReload with: hyprwhspr model reload\nRight-click: Restart service"
            ;;
        "stopped")
            icon=""
            text="$icon"
            tooltip="hyprwhspr: Stopped\n\nLeft-click: Start recording\nRight-click: Restart service"
            ;;
        *)
            icon="󰆉"
            text="$icon"
            tooltip="hyprwhspr: Unknown state\n\nLeft-click: Start recording\nRight-click: Restart service"
            class="error"
            state="error"
            ;;
    esac
    
    # Add mic status to tooltip if provided
    if [[ -n "$custom_tooltip" ]]; then
        tooltip="$tooltip\n$custom_tooltip"
    fi
    
    # Add cache-busting timestamp to tooltip (invisible but forces waybar refresh)
    # This ensures waybar sees each output as new, preventing stale state display
    local ts
    ts=$(_date_ms)
    tooltip="${tooltip}\n_ts:${ts}"
    
    # Escape newlines for JSON (replace \n with \\n)
    tooltip="${tooltip//$'\n'/\\n}"
    
    # Force waybar refresh by making text unique each time with zero-width space
    # Waybar may cache based on text field, so we add an invisible character
    # Using zero-width space (U+200B) - completely invisible but makes text unique
    # We cycle through a few zero-width spaces based on timestamp to ensure uniqueness
    local zws_count=$((ts % 10))
    local zws=""
    # Add 0-9 zero-width spaces based on timestamp (invisible but unique)
    printf -v zws '%*s' "$zws_count" ''
    zws="${zws// /$'\u200b'}"
    text="${text}${zws}"
    
    # Output JSON for waybar
    printf '{"text":"%s","class":"%s","tooltip":"%s"}\n' "$text" "$class" "$tooltip"
}

# Function to get current state with detailed error reasons
get_current_state() {
    local reason=""
    
    # Check if service is running
    if ! is_hyprwhspr_running; then
        # Distinguish failed from inactive
        if systemctl --user is-failed --quiet hyprwhspr.service; then
            local result exec_code
            result=$(systemctl --user show hyprwhspr.service -p Result --value 2>/dev/null)
            exec_code=$(systemctl --user show hyprwhspr.service -p ExecMainStatus --value 2>/dev/null)
            reason="service_failed:${result:-unknown}:${exec_code:-}"
            echo "error:$reason"; return
        else
            echo "stopped"; return
        fi
    fi
    
    # The service could not load its model; this outranks an earlier unload
    if [[ -f "$RUNTIME_DIR/model_failed" ]]; then
        echo "error:model_failed"; return
    fi

    # Service is running - check if model is manually unloaded
    local model_unloaded_file="$RUNTIME_DIR/model_unloaded"
    if [[ -f "$model_unloaded_file" ]]; then
        echo "unloaded"; return
    fi

    # Service is running - check if recording
    if is_hyprwhspr_recording; then
        # Recording is active - don't check audio levels (low levels are normal during speech pauses)
        # Only check mic availability when service is running but NOT recording
        echo "recording"; return
    fi

    # Check if mic is present and accessible
    # BUT: if recovery just succeeded (within last 5 seconds), give it grace period
    local recovery_file="$RUNTIME_DIR/recovery_result"
    local in_recovery_grace=false
    if [[ -f "$recovery_file" ]]; then
        local result=$(cat "$recovery_file" 2>/dev/null)
        local status="${result%%:*}"
        local rest="${result#*:}"
        local reason="${rest%%:*}"
        local timestamp="${rest#*:}"
        local current_time=$(_epoch)
        local result_age=$((current_time - timestamp))

        # If recovery succeeded within last 5 seconds, we're in grace period
        if [[ "$status" == "success" && $result_age -lt 5 ]]; then
            in_recovery_grace=true
        fi
    fi

    # Only check mic if NOT in recovery grace period
    if [[ "$in_recovery_grace" == "false" ]]; then
        if ! mic_present || ! mic_accessible; then
            echo "error:mic_unavailable"; return
        fi
    fi
    
    # Check for zero-volume signal from main app (mic present but not working)
    local zero_volume_file="$RUNTIME_DIR/.mic_zero_volume"
    if [[ -f "$zero_volume_file" ]]; then
        # Check file age - if recent (<60s), show error
        local file_age
        file_age=$(($(_epoch) - $(stat -c %Y "$zero_volume_file" 2>/dev/null || echo 0)))
        if [[ $file_age -lt 60 ]]; then
            echo "error:mic_no_audio"; return
        else
            # File is stale - remove it
            rm -f "$zero_volume_file" 2>/dev/null || true
        fi
    fi
    
    # Check PipeWire health (after mic check - less specific error)
    if ! is_pipewire_ok; then
        echo "error:pipewire_down"; return
    fi
    
    # Check model existence
    if ! model_exists; then
        echo "error:model_missing"; return
    fi
    
    echo "ready"
}

# One full reading: _SHOWN is what to display, _CAND what this reading found
read_status() {
    check_recovery_result
    probe_once
    _CAND="$(get_current_state)"
    _SHOWN="$(stabilize "$_CAND")"
    _MIC="$(mic_tooltip_line)"
}

emit_status() {
    local s r
    IFS=: read -r s r <<<"$_SHOWN"
    emit_json "$s" "$r" "$_MIC"
}

# The service's own signals, read without starting a process. While it is
# stopped there is no PID to watch, so systemctl is asked every other tick.
read_signals() {
    local f value
    if [[ -z "$_SVC_PID" || ! -d "/proc/$_SVC_PID" ]] && (( _TICK % 2 == 0 )); then
        _SVC_PID="$(systemctl --user show hyprwhspr.service -p MainPID --value 2>/dev/null)"
        [[ "$_SVC_PID" == [1-9]* ]] || _SVC_PID=""
    fi
    _SIGNALS="$_SVC_PID"
    for f in recording_status recovery_result; do
        value=""
        [[ -f "$RUNTIME_DIR/$f" ]] && read -r value 2>/dev/null < "$RUNTIME_DIR/$f"
        _SIGNALS+="|$value"
    done
    for f in model_failed model_unloaded .mic_zero_volume audio_level; do
        [[ -e "$RUNTIME_DIR/$f" ]] && _SIGNALS+="|$f"
    done
}

# The managed installation now in use; empty for other installs
read_generation() {
    _GENERATION=""
    read -rd '' _GENERATION 2>/dev/null < "${XDG_DATA_HOME:-$HOME/.local/share}/hyprwhspr/current.json"
}

# Print a line when the status changes, for bars that keep one process open.
# A signal triggers a full reading at once and another a second later, when
# files and systemd have settled. Otherwise one every 5 s catches the rest:
# microphone, PipeWire, model file. Time is counted in half-second ticks, as
# bash's SECONDS follows the wall clock and would stall when that is set back.
watch_status() {
    local idle signals="" key="" last="" due=0 printed=0 generation
    _SVC_PID="" _TICK=0
    read_generation
    generation="$_GENERATION"
    exec {idle}<> <(:)  # never has input: a read with a timeout sleeps without a fork
    # An update can remove this release; exit so the bar starts the new one.
    while [[ -f "${BASH_SOURCE[0]}" ]]; do
        read_signals
        if [[ "$_SIGNALS" != "$signals" ]] || (( _TICK >= due )); then
            # An update or a new backend: this process still has the old paths.
            read_generation
            [[ "$_GENERATION" == "$generation" ]] || exit 0
            read_status
            due=$((_TICK + 10))
            [[ "$_SIGNALS" == "$signals" && "$_CAND" == "$_SHOWN" ]] || due=$((_TICK + 2))
            signals="$_SIGNALS"
            key="$_SHOWN $_MIC"
            # Repeat an unchanged line each minute: a failed write is how a
            # leftover watcher learns that its bar is gone.
            if [[ "$key" != "$last" ]] || (( _TICK - printed >= 120 )); then
                emit_status 2>/dev/null || exit 0
                last="$key" printed=$_TICK
            fi
        fi
        read -rt 0.5 -u "$idle"
        (( $? > 128 )) || sleep 0.5  # not a timeout: never spin
        _TICK=$((_TICK + 1))
    done
}

# Main menu
case "${1:-status}" in
    "status")
        read_status
        emit_status
        ;;
    "watch")
        watch_status
        ;;
    "toggle")
        toggle_hyprwhspr
        IFS=: read -r s r <<<"$(get_current_state)"
        # Only output JSON if stdout is not a TTY (i.e., being called by Waybar)
        if [ ! -t 1 ]; then
            emit_json "$s" "$r" "$(mic_tooltip_line)"
        fi
        ;;
    "record")
        control_recording
        IFS=: read -r s r <<<"$(get_current_state)"
        # Only output JSON if stdout is not a TTY (i.e., being called by Waybar)
        if [ ! -t 1 ]; then
            emit_json "$s" "$r" "$(mic_tooltip_line)"
        fi
        ;;
    "start")
        if ! is_hyprwhspr_running; then
            if can_start_recording; then
                service_action "start" "Started" "normal"
            else
                show_notification "hyprwhspr" "No microphone available" "critical"
            fi
        fi
        IFS=: read -r s r <<<"$(get_current_state)"
        # Only output JSON if stdout is not a TTY (i.e., being called by Waybar)
        if [ ! -t 1 ]; then
            emit_json "$s" "$r" "$(mic_tooltip_line)"
        fi
        ;;
    "stop")
        if is_hyprwhspr_running; then
            service_action "stop" "Stopped" "low"
        fi
        IFS=: read -r s r <<<"$(get_current_state)"
        # Only output JSON if stdout is not a TTY (i.e., being called by Waybar)
        if [ ! -t 1 ]; then
            emit_json "$s" "$r" "$(mic_tooltip_line)"
        fi
        ;;
    "restart")
        service_action "restart" "Restarted" "normal"
        IFS=: read -r s r <<<"$(get_current_state)"
        # Only output JSON if stdout is not a TTY (i.e., being called by Waybar)
        if [ ! -t 1 ]; then
            emit_json "$s" "$r" "$(mic_tooltip_line)"
        fi
        ;;
    "health")
        # Kept for scripts. It never recovered anything: a Type=simple unit
        # can't sit in "activating". Stuck recording: hyprwhspr record cancel
        probe_once
        IFS=: read -r s r <<<"$(get_current_state)"
        # Only output JSON if stdout is not a TTY (i.e., being called by Waybar)
        if [ ! -t 1 ]; then
            emit_json "$s" "$r" "$(mic_tooltip_line)"
        fi
        ;;
    *)
        echo "Usage: $0 [status|watch|toggle|record|start|stop|restart|health]"
        echo ""
        echo "Commands:"
        echo "  status    - Show current status (JSON output)"
        echo "  watch     - Print status whenever it changes, until stopped"
        echo "  toggle    - Toggle hyprwhspr on/off"
        echo "  start     - Start hyprwhspr"
        echo "  stop      - Stop hyprwhspr"
        echo "  restart   - Restart hyprwhspr"
        echo "  health    - Same as status (kept for scripts)"
        ;;
esac
