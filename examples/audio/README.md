# Audio Transcription and Translation Benchmarking

This example benchmarks OpenAI-compatible audio endpoints using the
`audio_transcription` (`POST /v1/audio/transcriptions`) and
`audio_translation` (`POST /v1/audio/translations`) API types.

## What is measured

Each request uploads a WAV clip as `multipart/form-data` (`file` and `model`
form fields) and reads the JSON `{"text": ...}` response.

- **Reported:** request latency, requests per second, audio throughput
  (`audios_per_sec`), audio duration (`audio.seconds`), and output tokens from
  the transcript. Input tokens come from server `usage` (`prompt_tokens` or
  `input_tokens`) when present, otherwise 0.
- **Not reported:** TTFT, TPOT, ITL and NTPOT, because `streaming` is not
  supported in v1.
- **Current limitation:** `data.type: synthetic` with `data.multimodal.audio`
  generates silent 16 kHz mono PCM WAV clips. That exercises upload, audio
  encoding and endpoint overhead, not full speech-to-text decoding.

## Usage

Supported server types are `vllm`, `sglang` and `mock`. Supported data types
are `synthetic` (with `data.multimodal.audio`, no `input_distribution` or
`output_distribution` needed) and `mock`.

Start a vLLM server with a Whisper model:

```bash
vllm serve openai/whisper-large-v3
```

Run transcription:

```bash
inference-perf --config-file examples/audio/config.yml
```

Run translation by overriding `api.type`:

```bash
inference-perf --config-file examples/audio/config.yml \
  --api.type audio_translation
```
