# Cohere Transcribe

Cohere Transcribe 2.0 speaks 14 languages. It runs on CPU or NVIDIA GPU.

Two sizes:

| Model | Size | Cohere's English WER |
|-------|------|----------------------|
| 2.0 Nano | ~0.9 GB | 5.22% |
| 2.0 | ~4.3 GB | 4.39% |

Error rates are Cohere's own figures. See the [release notes](https://cohere.com/blog/transcribe-2).

**Supported languages:** English, German, French, Italian, Spanish, Portuguese, Greek, Dutch, Polish, Arabic, Vietnamese, Chinese, Japanese, Korean

Leave `language` unset and the model detects it. Detection is weaker on clips under four seconds. For short dictation, set `language`.

## Setup

Run `hyprwhspr setup` and select **Cohere**, then pick a model:

- **Auto** runs Nano on CPU and 2.0 on a GPU with 6 GB or more.
- **2.0 Nano** is fast and small.
- **2.0** is the most accurate.

Setup downloads the model. No Hugging Face token is needed.

To switch models later, run setup again or `hyprwhspr model download 2.0`.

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

GPUs run bfloat16. A `float16` setting becomes bfloat16, because true float16 overflows the model's attention mask. CPU runs float32.

Models live in `~/.cache/huggingface/hub/`.

## Upgrading from 03-2026

Re-run `hyprwhspr setup` to move to 2.0. The old model stays in the cache until you delete it. `hyprwhspr model status` names it.
