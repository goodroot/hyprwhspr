# Cohere Transcribe

A 2B-parameter speech model for 14 languages. Runs on CPU or NVIDIA GPU; a GPU is recommended for faster transcription. See Cohere’s [release benchmarks](https://huggingface.co/blog/CohereLabs/cohere-transcribe-03-2026-release) for measured accuracy and throughput.

**Supported languages:** English, German, French, Italian, Spanish, Portuguese, Greek, Dutch, Polish, Arabic, Vietnamese, Chinese, Japanese, Korean

This model has no language detection, so `language` must be set: `null` transcribes as English, and
any code outside the list above is refused rather than transcribed. `hyprwhspr status` shows which
language is in effect.

**Model weights:** roughly 4 GB at bfloat16 on GPU, or 8 GB at float32 on CPU. Allow additional memory for inference.

## Setup

Cohere Transcribe is a **gated model** on Hugging Face — you must accept the license before downloading.

1. Accept the license agreement at: [huggingface.co/CohereLabs/cohere-transcribe-03-2026](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026)
2. Generate a read token at: [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
3. Run `hyprwhspr setup` and select **Cohere** — you will be prompted for your token

The model (~4 GB) is downloaded during setup. Your token is stored in `~/.config/hyprwhspr/credentials.json` with owner-only permissions and used to authenticate downloads from Hugging Face.

## Configuration

```jsonc
{
    "transcription_backend": "cohere-transcribe",
    "cohere_transcribe_device": "auto",      // auto | cuda | cpu
    "cohere_transcribe_dtype": "bfloat16",   // bfloat16 (GPU default) | float32 (CPU)
    "cohere_transcribe_compile": false       // torch.compile for faster throughput (adds warmup on first call)
}
```

On GPU the model defaults to **bfloat16** (its native precision). A `float16` setting is accepted but coerced to bfloat16 — true float16 (IEEE half) overflows the model's attention mask, so it is not usable here. Use `float32` (default on CPU) to force full precision.

Model stored in: `~/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-03-2026/`
