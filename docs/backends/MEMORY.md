# Memory management

A local model lives in memory while the service runs: VRAM on a GPU, RAM on CPU. Cloud backends hold none.

## What each model needs

Roughly, at default settings:

| Model | Backend | Memory |
|-------|---------|-------:|
| Parakeet v3 · Orukeet | [Parakeet](PARAKEET.md) | 1 GB |
| Parakeet v3 | [Parakeet.cpp](PARAKEET_CPP.md) | 0.9 GB |
| Whisper `base` | [whisper.cpp](WHISPER_CPP.md) · [faster-whisper](FASTER_WHISPER.md) | ~150 MB |
| Whisper `small` | whisper.cpp · faster-whisper | ~490 MB |
| Whisper `large-v3-turbo` | whisper.cpp · faster-whisper | 1.6 GB |
| Whisper `large-v3` | whisper.cpp · faster-whisper | ~3 GB |
| Qwen3-ASR 0.6B | [Qwen3-ASR](QWEN3_ASR.md) | ~1.0 GB + context |
| Qwen3-ASR 1.7B | Qwen3-ASR | ~2.4 GB + context |
| Cohere Transcribe 2.0 Nano | [Cohere Transcribe](COHERE_TRANSCRIBE.md) | ~0.9 GB on GPU · ~1.8 GB on CPU |
| Cohere Transcribe 2.0 | Cohere Transcribe | ~4.3 GB on GPU · ~8.6 GB on CPU |
| — | [REST API](REST_API.md) · [Realtime WebSocket](REALTIME_WEBSOCKET.md) | none |

Whisper and Cohere figures are weight sizes; allow additional memory for inference. In use, Cohere on CPU reached ~3.4 GB for Nano and ~13 GB for 2.0; a CPU with native bfloat16 needs about half that. On NVIDIA, ~1.5 GB and ~5 GB. Cohere's Auto model choice selects full 2.0 on NVIDIA with at least 6 GB of total VRAM, or Nano otherwise. It does not check how much VRAM other applications are using. Qwen3-ASR's context adds ~0.9 GB at the default 8192 tokens.

## Spending less

- **Smaller model.** Whisper `base` or `small`, Qwen3-ASR `0.6b-q8_0`, Cohere `2.0-nano`.
- **Quantize.** Parakeet runs `int8` by default (`onnx_asr_quantization`); keep it. faster-whisper's `auto` compute type is `int8`; `float16` and `float32` cost more.
- **Keep Parakeet's batch at 1.** `onnx_asr_vad_batch_size` trades memory for speed on long GPU recordings. Larger batches can hold several GB.
- **Keep Cohere on bfloat16.** The default. `float32` doubles the footprint. CPUs without native bfloat16 use `float32` regardless.
- **Trim Qwen3-ASR's context.** `qwen3_asr_ctx_size` sizes the KV cache, ~112 KiB per token on the 1.7B. `null` means llama.cpp's 32000, ~3.5 GB.
- **Move to CPU.** Frees VRAM, spends RAM.
- **Go remote.** A cloud or self-hosted backend keeps memory off this machine.
- **Share the model.** `hyprwhspr transcribe` borrows an idle service's model rather than loading a second.

## Unload and reload

Need the GPU back for a game or a local LLM? Unload the model. The service stays up, shortcuts stay bound:

```bash
hyprwhspr model unload   # Free the model's VRAM or RAM
hyprwhspr model reload   # Load it again
```

While unloaded, recording is refused with a notification, the Waybar module shows a `󰒲` sleep icon, and the tray icon shows a muted mic. Works on every local backend; Qwen3-ASR stops its sidecar. Cloud backends have nothing to unload.

Bind both in `~/.config/hypr/hyprland.conf`:

```bash
# Free the GPU before starting a local LLM
bindd = SUPER ALT, U, Unload speech model, exec, hyprwhspr model unload

# Reclaim dictation when done
bindd = SUPER ALT, L, Reload speech model, exec, hyprwhspr model reload
```

## Unload when idle

Let the model go on its own:

```jsonc
{
    "model_idle_unload_minutes": 10   // 0 (default) = never
}
```

After ten idle minutes the local model leaves memory. Recording, processing and open long-form sessions keep it loaded. Cloud backends are unaffected.

The next recording brings it back: speak as usual, the model loads while you talk. Text lands once it is ready. File transcription wakes it too. In long-form mode, the first start requests a reload; try again once the model is ready.

By default, an alert marks the unload and recording status explains the wait. [`notification_level`](../usage/FEEDBACK.md#notifications) controls alerts; `mic_osd_enabled` controls recording status.

If the model cannot load, the audio is kept. The notification gives the command to transcribe it. Cancelled audio is discarded. If saving fails too, the notification says the dictation was lost.

Unloading by hand still holds until `hyprwhspr model reload`, including across suspend and resume. Reload also wakes a model unloaded by the idle timer; if it is already loaded, nothing changes.

## Load on first use

Skip the load at start:

```jsonc
{
    "model_load_on_startup": false   // true (default) = load at start
}
```

The service starts without the model. The first recording loads it while you speak. In long-form mode, the first start loads it; start again once it is ready. Cloud backends load at start. Pair it with `model_idle_unload_minutes` to let the model go again.
