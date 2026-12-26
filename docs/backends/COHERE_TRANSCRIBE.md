# Cohere Transcribe

Cohere Transcribe 2.0 transcribes 14 languages. Nano is the smaller model for CPU dictation; the full model offers higher accuracy on Cohere's benchmarks. Both run on CPU or NVIDIA GPU.

Two sizes:

| Model | Download size | Cohere's English WER |
|-------|------|----------------------|
| 2.0 Nano | ~0.9 GB | 5.22% |
| 2.0 | ~4.3 GB | 4.39% |

Error rates are Cohere's own figures. See the [release notes](https://cohere.com/blog/transcribe-2).

### Which to choose

| Runs on | English WER | Storage | Memory in use | Wait after 11 s of speech |
|---------|------------:|--------:|--------------:|--------------------------:|
| Nano, CPU | 5.22% | ~3.5 GB | ~3.4 GB RAM | ~0.4 s |
| 2.0, CPU | 4.39% | ~7 GB | ~13 GB RAM | ~1.2 s |
| Nano, NVIDIA | 5.22% | ~12 GB | ~1.5 GB VRAM | <0.1 s |
| 2.0, NVIDIA | 4.39% | ~16 GB | ~5 GB VRAM | ~0.1 s |

Start with Nano. 2.0 makes about one fewer mistake every 120 words.

On a CPU with native bfloat16, such as AMD Zen 4 and newer, both models take about half the memory and half the time shown. To check: `lscpu | grep avx512_bf16`.

Measured with the [Nix package](../integrations/NIX.md) on a Ryzen 9 9950X and RTX 4070 Ti SUPER; other hardware and installs differ. Storage includes the Python environment.

**Supported languages:** English, German, French, Italian, Spanish, Portuguese, Greek, Dutch, Polish, Arabic, Vietnamese, Chinese, Japanese, Korean

Leave `language` unset and the model detects it. Detection is weaker on clips under four seconds. For short dictation, set `language`.

## Setup

For automatic selection, run `hyprwhspr setup auto`. To choose yourself, run `hyprwhspr setup` and select **Cohere**, then pick a model:

- **Auto** selects 2.0 on NVIDIA with at least 6 GB of total VRAM, or Nano otherwise. Forcing CPU selects Nano.
- **2.0 Nano** is fast and small.
- **2.0** has the lower error rate on Cohere's benchmarks.

Setup downloads the model. No Hugging Face token is needed. Behind a slow or blocked link, set `HF_ENDPOINT` to a Hugging Face mirror before running setup.

Auto checks total GPU memory, not currently free memory. Nano can also run on a smaller NVIDIA GPU. On CPU, Nano uses up to 3.4 GB of RAM. See [which to choose](#which-to-choose) and [memory requirements](MEMORY.md).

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

GPUs default to bfloat16; `float32` uses more memory. A `float16` setting becomes bfloat16, because true float16 overflows the model's attention mask. CPUs run bfloat16 where it is native and float32 elsewhere, on one thread per real core, up to 8. `threads` changes the 8, never past the real cores.

Models live in `~/.cache/huggingface/hub/`.

## Run it on another machine

To keep the model off your laptop, serve it from a GPU box on your network and point hyprwhspr at it. vLLM publishes a Cohere build with an OpenAI-style transcription endpoint:

```bash
docker run -d --name cohere-transcribe --gpus all --ipc host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:cohere-asr-v2 \
  CohereLabs/cohere-transcribe-2.0-nano-vllm \
  --trust-remote-code --gpu-memory-utilization 0.2 --max-num-seqs 4 \
  --api-key your-server-key
```

Use `CohereLabs/cohere-transcribe-2.0-vllm` for the full model. The image needs an NVIDIA driver with CUDA 13 support.

- vLLM reserves most of the GPU by default. `--gpu-memory-utilization` caps it, so other models can share the card; raise it if the server won't start.
- Without `--api-key` the endpoint is open to anyone who can reach the port, and Docker-published ports bypass `ufw`. Use a key, a firewall rule or a reverse proxy.

Then run `hyprwhspr setup`, choose **REST API**, then **Cohere Transcribe on vLLM**. Setup asks for the server URL, the model name and a language. The model name is the one the server serves (its `--served-model-name`, if you set one).

Over the network, a few things differ from running the model in hyprwhspr:

- Set `language`. Very short clips can come back empty when the server has to detect it.
- vLLM ignores the `prompt` field, so `whisper_prompt` has no effect.
- `cohere_transcribe_mode` and the `cohere_transcribe_*` settings apply only to the local backend.

## Upgrading from 03-2026

Re-run `hyprwhspr setup` to move to 2.0. The old model stays in the cache until you delete it. `hyprwhspr model status` names it.
