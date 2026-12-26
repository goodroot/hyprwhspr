"""One log line saying where a dictation's wait went. Numbers only, never the text."""

# Shorter waits are the check itself, not a model loading.
_WAKE_VISIBLE_SECONDS = 0.05


def format_timing(audio, wake, transcribe, paste, total):
    """Every argument in seconds; total runs from the end of speech to the paste."""
    parts = [f"{audio:.1f}s audio"]
    if wake >= _WAKE_VISIBLE_SECONDS:
        parts.append(f"model load {wake:.2f}s")
    parts += [f"transcribe {transcribe:.2f}s", f"paste {paste:.2f}s", f"total {total:.2f}s"]
    return "[TIMING] " + " · ".join(parts)
