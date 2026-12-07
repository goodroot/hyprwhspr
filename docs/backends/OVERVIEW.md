# Choosing a backend

**Quick pick by hardware:**

- **CPU or NVIDIA GPU, automatic setup** → [Cohere Transcribe](COHERE_TRANSCRIBE.md)
- **AMD / Intel GPU** → [Parakeet.cpp](PARAKEET_CPP.md) · [whisper.cpp](WHISPER_CPP.md) (Vulkan) for 99 languages
- **Other CPU options** → [Parakeet](PARAKEET.md) or [faster-whisper](FASTER_WHISPER.md)
- **ARM64** → [Parakeet](PARAKEET.md)
- **Chinese, Japanese or Korean** → [Qwen3-ASR](QWEN3_ASR.md)
- **No local setup** → [REST API](REST_API.md)

| Model | Engine | Runs on | Arch | Languages |
|-------|--------|---------|------|-----------|
| Parakeet v3 | ONNX | CPU · NVIDIA | x64 · ARM64 | 25 European |
| Orukeet † | ONNX | CPU · NVIDIA | x64 · ARM64 | 25 European |
| Parakeet v3 † | Parakeet.cpp | CPU · Vulkan | x64 · ARM64 | 25 European |
| Whisper turbo | whisper.cpp · faster-whisper | CPU · NVIDIA · Vulkan | x64 · ARM64 | 99 |
| Cohere Transcribe 2.0 Nano · 2.0 | PyTorch | CPU · NVIDIA | x64 · ARM64 | 14 |
| Qwen3-ASR 1.7B † | llama.cpp | CPU · Vulkan | x64 | 30 |

Speed and accuracy depend on your hardware, language and audio. ARM64 runs on CPU. † Experimental.
See [memory requirements](MEMORY.md) before choosing a model. Whisper also offers smaller models: [faster-whisper](FASTER_WHISPER.md#available-models), [whisper.cpp](WHISPER_CPP.md#available-models).

Cloud or your own server: [REST API](REST_API.md) and [Realtime WebSocket](REALTIME_WEBSOCKET.md). Speed and accuracy follow the provider.

`hyprwhspr setup auto` installs Cohere Transcribe 2.0: Nano for CPU dictation, or the full model on NVIDIA with at least 6 GB of total VRAM. Smaller NVIDIA GPUs use Nano. Setup downloads the selected model; no Hugging Face token is needed. AMD/Intel systems use Nano on CPU; choose a Vulkan backend explicitly for GPU acceleration.

Nix starts new configurations with Nano on CPU. Run `hyprwhspr config init` then `hyprwhspr model download` before first use (~0.9 GB download; ~1.8 GB CPU RAM for weights plus inference overhead). Existing configurations are preserved; explicitly edit the backend, model, and device to migrate. See [Nix setup](../integrations/NIX.md#first-run) for migration and the explicit full 2.0 CPU option.

## Model commands

`hyprwhspr model` commands route automatically to the configured local backend.
For cloud backends (`rest-api` and `realtime-ws`), model operations are not
applicable and exit nonzero.

```bash
hyprwhspr model status            # Check if model is downloaded/cached
hyprwhspr model list              # Show model info for active backend
hyprwhspr model download [model]  # Download or re-download model
hyprwhspr model unload            # Free its memory; the service keeps running
hyprwhspr model reload            # Reload the model after an unload
```

Models are downloaded automatically during `hyprwhspr setup`; use `model download` to re-download if needed. To free memory, see [Memory management](MEMORY.md).
