import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';

const TAP_WINDOW_MS = 350;
const HYPRWHSPR = 'hyprwhspr';

function activeRecording() {
    for (const [name, active, cleanup] of [
        ['longform_state', 'RECORDING', 'stop'],
        ['recording_status', 'true', 'cancel'],
    ]) {
        const path = GLib.build_filenamev([GLib.get_user_runtime_dir(), 'hyprwhspr', name]);
        try {
            const [, bytes, etag] = Gio.File.new_for_path(path).load_contents(null);
            if (new TextDecoder().decode(bytes).trim() === active)
                return {cleanup, etag};
        } catch (e) {
            if (!e.matches(Gio.IOErrorEnum, Gio.IOErrorEnum.NOT_FOUND))
                throw e;
        }
    }
    return null;
}

function record(action, ...args) {
    const flags = action === 'start' ? Gio.SubprocessFlags.STDOUT_PIPE : Gio.SubprocessFlags.NONE;
    try {
        return Gio.Subprocess.new([HYPRWHSPR, 'record', action, ...args], flags);
    } catch (e) {
        console.error(`Dictation taps: ${e.message}`);
        return null;
    }
}

// Only clean up a confirmed start while its original state file is unchanged.
export default class DictationTaps extends Extension {
    enable() {
        this._lastTap = null;
        this._signal = global.connect('locate-pointer', () => this._tap());
    }

    disable() {
        global.disconnect(this._signal);
        this._signal = null;
        this._release();
    }

    _tap() {
        const now = GLib.get_monotonic_time() / 1000;
        if (this._lastTap === null || now - this._lastTap > TAP_WINDOW_MS) {
            this._lastTap = now;
            return;
        }

        this._lastTap = null;
        if (activeRecording())
            this._stop();
        else
            this._start();
    }

    _stop() {
        this._pending = null;
        this._owned = null;
        record('stop');
    }

    _start() {
        if (this._pending)
            return;

        this._owned = null;
        const start = record('start');
        if (!start)
            return;

        const signal = this._signal;
        this._pending = start;
        start.communicate_utf8_async(null, null, (proc, result) => {
            const pending = this._pending === start;
            if (pending)
                this._pending = null;

            const [, output] = proc.communicate_utf8_finish(result);
            if (!pending || !proc.get_successful() || !output?.includes('[SUCCESS] Recording started'))
                return;

            this._owned = activeRecording();
            if (this._signal !== signal)
                this._release();
        });
    }

    _release() {
        const owned = this._owned;
        this._owned = null;
        if (!owned?.etag)
            return;

        const current = activeRecording();
        if (current?.cleanup === owned.cleanup && current.etag === owned.etag)
            record(owned.cleanup);
    }
}
