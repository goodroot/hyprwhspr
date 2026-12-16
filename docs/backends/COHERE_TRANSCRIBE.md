# Cohere Transcribe

Cohere Transcribe 2.0 transcribes 14 languages. Nano is the smaller model for CPU dictation; the full model offers higher accuracy on Cohere's benchmarks. Both run on CPU or NVIDIA GPU.

Two sizes:

| Model | Download size | Cohere's English WER |
|-------|------|----------------------|
| 2.0 Nano | ~0.9 GB | 5.22% |
| 2.0 | ~4.3 GB | 4.39% |

Error rates are Cohere's own figures. See the [release notes](https://cohere.com/blog/transcribe-2).

**Supported languages:** English, German, French, Italian, Spanish, Portuguese, Greek, Dutch, Polish, Arabic, Vietnamese, Chinese, Japanese, Korean

Leave `language` unset and the model detects it. Detection is weaker on clips under four seconds. For short dictation, set `language`.

## Setup

For automatic selection, run `hyprwhspr setup auto`. To choose yourself, run `hyprwhspr setup` and select **Cohere**, then pick a model:

- **Auto** selects 2.0 on NVIDIA with at least 6 GB of total VRAM, or Nano otherwise. Forcing CPU selects Nano.
- **2.0 Nano** is fast and small.
- **2.0** has the lower error rate on Cohere's benchmarks.

Setup downloads the model. No Hugging Face token is needed. Behind a slow or blocked link, set `HF_ENDPOINT` to a Hugging Face mirror before running setup.

Auto checks total GPU memory, not currently free memory. Nano can also run on a smaller NVIDIA GPU. On CPU, allow roughly 1.8 GB for Nano's weights, plus inference overhead. See [memory requirements](MEMORY.md).

To switch models later, run setup again and choose the model. `hyprwhspr model download 2.0` only downloads it; it does not change your configured model.

## Configuration

```jsonc
{
    "transcription_backend": "cohere-transcribe",
    "cohere_transcribe_model": "auto",       // auto | 2.0-nano | 2.0
    "cohere_transcribe_mode": "clean",       // clean | verbatim
    "cohere_transcribe_device": "auto",      // auto | cuda | cpu
    "cohere_transcribe_dtype": "bfloat16"    // bfloat16 | float32
}
```

`clean` drops fillers and false starts. `verbatim` keeps every word.

GPUs default to bfloat16; `float32` uses more memory. A `float16` setting becomes bfloat16, because true float16 overflows the model's attention mask. CPU runs float32.

Models live in `~/.cache/huggingface/hub/`.

## Upgrading from 03-2026

Re-run `hyprwhspr setup` to move to 2.0. The old model stays in the cache until you delete it. `hyprwhspr model status` names it.
