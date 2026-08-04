# parakeet-asr

Offline speech-to-text over an OpenAI-compatible HTTP endpoint, serving NVIDIA's [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3). Send an audio file, get a transcript. No PyTorch, no NeMo — numpy and ONNX Runtime, with ffmpeg for decoding.

Built for long, pause-heavy, multilingual recordings: voice memos, dictations, interviews. Auto-detects 25 European languages. Runs on an NVIDIA GPU or CPU-only.

```bash
docker compose -f docker/compose.yaml --profile cpu-prod up -d

curl -s http://localhost:8000/v1/audio/transcriptions -F file=@recording.m4a
# {"text": "..."}
```

## Why this exists

The model cannot transcribe a long file in one pass, and the obvious ways to split it produce bad transcripts. Getting the split right is what this project is for; everything else is plumbing.

**The model has a silent length cliff.** Its ONNX export returns an empty string for any input longer than roughly 60–80 seconds — no error, no warning, just `{"text": ""}`. Past ~13 minutes it crashes outright on an encoder-frame cap baked into the graph. Both limits are properties of the exported graph, so they are identical on every machine.

**Naive chunking makes the model hallucinate.** Feeding it many short fragments — which is what per-segment VAD does — produces invented English filler at fragment edges: "Okay.", "Yeah.", "Mm-hmm." The more edges, the more filler.

So chunks must be short enough to clear the cliff, few enough to avoid edge hallucination, and cut only where nobody is speaking.

## How the chunking works

Voice-activity detection finds where speech is. A greedy packer then **glues consecutive speech regions into a few large chunks** instead of transcribing each region on its own:

```
VAD regions   ▂▂▂▂  ▂▂▂▂  ▂▂  ▂▂▂▂▂▂▂         ▂▂▂  ▂▂▂▂
              0-6   7-13 14-17  18-29         37-42 43-50
                                       ↑ 8s gap > join-gap
packed        └────── chunk 1 ──────┘        └── chunk 2 ──┘
                       0-29s                      37-50s
```

A region joins the current chunk while the silence gap to it is under the join-gap and the result stays within the target. Otherwise the chunk closes and a new one opens — so **cuts land in silence, never mid-word**. A single region longer than the maximum is force-split, the one case where a cut can fall inside speech.

Measured on a 28-minute multilingual recording, against `onnx-asr`'s built-in segment merger tuned to its own best settings:

| | Chunks | Mean length | Hallucinated filler |
|---|---|---|---|
| Built-in merger | 169 | 4.2s | 19 |
| **This packer** | **59** | **15.7s** | **4** |

**79% less filler, same content.** Fewer, bigger chunks mean fewer edges.

Two things worth knowing. Silence is not the reason VAD is here — this model does *not* hallucinate on silence, unlike Whisper; pure silence and noise correctly return `""`. VAD earns its place purely as the chunker. And the residual 4 filler hits are the model on genuinely short isolated utterances, a floor that chunking cannot reach.

## API

### `POST /v1/audio/transcriptions`

`multipart/form-data` with a `file` field. Any format ffmpeg can decode.

```json
{ "text": "the transcript as one string" }
```

Chunking is invisible to the caller — the response is one joined string. Audio with no detectable speech returns `{"text": ""}` and HTTP 200; an empty transcript is the truthful answer, not an error.

There is no `language` field. Parakeet-TDT auto-detects and ignores language hints entirely, so accepting one would be a lie.

Errors use the OpenAI envelope, `{"error": {"message", "type", "code"}}`: undecodable audio 400, missing `file` 422, too large 413.

### `GET /health`

`200 {"status": "ok"}` whenever the process can serve. It deliberately does **not** report whether the model is loaded — the model is transient by design, so readiness here means "can accept a request," not "is warm."

## Images

| Tag | Backend | Notes |
|-----|---------|-------|
| `:latest` | CPU (`onnxruntime`) | Small, runs anywhere |
| `:cuda` | GPU (`onnxruntime-gpu` + bundled CUDA/cuDNN) | Larger; still runs without a GPU |

```bash
docker compose -f docker/compose.yaml --profile cpu-prod up -d    # CPU
docker compose -f docker/compose.yaml --profile cuda-prod up -d   # GPU
```

The GPU image carries its CUDA libraries as pip wheels, so the host needs only the [nvidia-container-toolkit](https://github.com/NVIDIA/nvidia-container-toolkit) for device passthrough — no CUDA install, no CUDA base image.

Model weights (~2.4 GB) download on first run into a mounted HuggingFace cache rather than being baked into the image. Mount a volume at `/app/data` to keep them across restarts; the compose file already does.

## Model lifecycle

The model loads on the first request that needs it and unloads after `PARAKEET_MODEL_UNLOAD_AFTER_SECONDS` of inactivity. An idle instance holds no model memory — verified on an RTX 2070, where VRAM drops from 3564 MiB to 148 MiB (the CUDA context) on unload. The cost is a few seconds of reload on the next request, since weights come from the local cache rather than the network.

Requests are serialized: one transcription at a time, and load, unload, and in-flight work are mutually exclusive.

## Configuration

Environment variables, prefixed `PARAKEET_`. Defaults are the measured values and need no tuning.

| Variable | Default | Meaning |
|----------|---------|---------|
| `PARAKEET_DEVICE` | `auto` | `auto` prefers CUDA, falls back to CPU; `cpu` forces CPU |
| `PARAKEET_LOG_LEVEL` | `INFO` | `INFO` reports model load/unload and the active provider |
| `PARAKEET_MODEL_UNLOAD_AFTER_SECONDS` | `300` | Idle unload; `0` keeps the model resident |
| `PARAKEET_CHUNK_TARGET_SECONDS` | `35.0` | Preferred chunk length |
| `PARAKEET_CHUNK_MAX_SECONDS` | `50.0` | Hard ceiling, kept under the length cliff |
| `PARAKEET_CHUNK_JOIN_GAP_SECONDS` | `3.0` | Silence gap below which regions are glued together |
| `PARAKEET_SPEECH_PAD_SECONDS` | `0.2` | Padding on each side of a chunk |
| `PARAKEET_VAD_THRESHOLD` | `0.5` | Silero speech-probability threshold |
| `PARAKEET_MAX_UPLOAD_BYTES` | `2147483648` | Reject larger uploads (413); `0` disables |

If a GPU is requested but the CUDA libraries fail to load, ONNX Runtime silently falls back to CPU. The service detects this and logs a warning rather than leaving you to wonder why it got slow.

## Development

Requires [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just).

```bash
just check   # format, lint, type-check
just test    # tests with coverage
```

The `just docker-*` recipes drive the dev container, which bind-mounts the source. CPU by default:

```bash
just docker-up                     # CPU
ONNX_VARIANT=cuda just docker-up   # GPU
just docker-logs -f
just docker-down
```

## Caveats

- The ONNX weights are a [community conversion](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx), not an official NVIDIA release.
- `onnx-asr` is pinned exactly. Getting *raw* VAD regions — rather than the library's over-segmented merge — requires two private methods, so a patch release can break it. Upgrading means re-checking both against real audio.
- `:cuda` pins `onnxruntime-gpu` to the 1.26 line, the last targeting CUDA 12. The 1.27 line moved to CUDA 13, whose runtime wheels are not published.
- One request at a time; no streaming, no timestamps, no auth.

## License

This project is MIT licensed. The model weights it downloads at runtime are not part of it and carry their own terms: Parakeet TDT 0.6B v3 and the ONNX conversion are both [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), which permits commercial use and requires attribution to NVIDIA.
