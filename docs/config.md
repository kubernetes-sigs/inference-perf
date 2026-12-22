# Configuration Guide

## Table of Contents

1. [Overview](#overview)
2. [Configuration Structure](#configuration-structure)
   - [API Configuration](#api-configuration)
   - [Data Generation](#data-generation)
   - [Load Configuration](#load-configuration)
   - [Model Server](#model-server)
   - [Metrics Collection](#metrics-collection)
   - [Reporting](#reporting)
   - [Storage](#storage)
   - [Tokenizer](#tokenizer)
   - [Credentials](#credentials)
   - [Observability](#observability)
3. [Full Configuration Examples](#full-configuration-examples)
4. [Advanced Use Cases](#advanced-use-cases)
   - [OpenTelemetry Trace Replay](#opentelemetry-trace-replay)

## Overview

This document provides complete documentation for all configuration options available in the Kubernetes Inference Performance Benchmark tool.

## Configuration Structure

### API Configuration

Controls the API interaction behavior. If SLO headers are present, each request is evaluated for SLO compliance and SLO-related metrics are reported:

```yaml
api:
  type: completion             # API type (completion|chat|anthropic_messages|responses|embeddings|rerank|sglang_generate|ollama_generate|ollama_chat|audio_transcription|audio_translation|vllm_generative_scoring|vllm_generate)
  streaming: true             # Enable streaming for TTFT, ITL, and TPOT metrics
  headers:                     # Optional custom HTTP headers
    x-inference-model: llama
    x-routing-strategy: round-robin
    x-slo-tpot-ms: "2"
    x-slo-ttft-ms: "1000"
  slo_unit: "ms"               # Optional SLO unit (e.g., ms, s), default is ms
  slo_tpot_header: "x-slo-tpot-ms"        # Optional header name for TPOT SLO Header, default is x-slo-tpot-ms
  slo_ttft_header: "x-slo-ttft-ms"        # Optional header name for TTFT SLO Header, default is x-slo-ttft-ms
  slo_request_latency_header: "x-slo-request-latency-ms" # Optional header name for request latency/deadline SLO, default is x-slo-request-latency-<slo_unit>
  clean_tool_schemas: false    # Optional: rewrite tool schemas for strict servers (see below), default is false
  return_token_ids: false      # Optional: build the token timeline from token ids the server returns (see below), default is false
```  

`type: responses` sends each request to `/v1/responses` with the whole conversation as `input` and `store: false`, so the server keeps no state between requests (stateless mode). Streamed text comes from `response.output_text.delta` events and reasoning from `response.reasoning_text.delta`; usage and the finish reason come from the terminal `response.completed` or `response.incomplete` event (`max_output_tokens` when the output budget ran out). It works with the `random`, `synthetic`, `shareGPT` and `mock` data generators, on the `vllm` and `mock` server types. `response_format` is not supported for it.

Tool parameter schemas (from trace replay or agentic datagen) are sent to the server unchanged by default. Some servers reject valid JSON Schema that they do not support. For example, vLLM with the xgrammar backend and llm-d-inference-sim reject `default`, `title`, numeric/array constraints, `anyOf`/`oneOf`, object-valued `additionalProperties` and `type: object` without `properties`. Set `clean_tool_schemas: true` to rewrite each schema into a subset these servers accept. This applies to `chat` (`tools[].function.parameters`) and `anthropic_messages` (`tools[].input_schema`). The rewrite changes the prompt the server tokenizes, so enable it only when the server rejects the recorded schemas. This also means the token count emitted from the server is different from the client-side tokenization.

Set `return_token_ids: true` to send `return_token_ids` with every request. A server that supports it (vLLM) then returns the ids of the tokens each streamed chunk generated, and the token timeline is built from those ids instead of from re-tokenized text. See [token ids from the server](metrics.md#token-ids-from-the-server). It needs `streaming: true` and `type: chat` or `completion`. The first chunk of each response also carries the prompt's ids, so responses to long prompts get larger. A server that does not know the field may reject the request.

With `type: embeddings`, requests go to `/v1/embeddings`. Embeddings responses have no generated tokens, so `streaming` and `response_format` are not supported and TTFT, TPOT, ITL and NTPOT are not reported. Request options go under `embeddings`:

```yaml
api:
  type: embeddings
  embeddings:                  # Optional; only valid with type: embeddings
    batch_size: 16             # Input strings per request (default: 1)
    dimensions: 512            # Optional embedding size; default is the model's
    encoding_format: float     # Optional: float|base64; default is the server's
```

With `type: rerank`, requests go to `/v1/rerank` by default. A rerank request scores a query against a list of documents and generates no tokens, so `streaming` and `response_format` are not supported and TTFT, TPOT, ITL and NTPOT are not reported. There is no single rerank wire format across vendors, so the route and request field names are configurable under `rerank`:

```yaml
api:
  type: rerank
  rerank:                      # Optional; only valid with type: rerank
    document_count: 20         # Documents scored per query (default: 10)
    route: /v1/rerank          # Optional; vLLM also serves /rerank and /v2/rerank
    query_field: query         # Optional request field name for the query
    documents_field: documents # Optional request field name for the documents list
    top_n: 5                   # Optional; ask the server to return only the top N results
```

With `type: vllm_generative_scoring`, requests go to vLLM's `/generative_scoring` route, which scores a query against a list of items with a generative model: one prompt per item, the query followed by the item, and per item the next-token probability of the first label token id. The response is one score per item and no text, so `streaming` and `response_format` are not supported and TTFT, TPOT and ITL are not reported. vLLM counts each item's decode step as one completion token, and `usage` is reported as sent. NTPOT is not reported while `report.request_lifecycle.use_server_output_tokens` is `false` (the default). With it `true`, the server's count is the output, so NTPOT is the request latency divided by the items scored, and the output token rates, `ntpot` goodput and the BR v0.2 `output_length` count scored items too. The label token ids depend on the model's vocabulary and have no default, so the options are required:

```yaml
api:
  type: vllm_generative_scoring
  vllm_generative_scoring:          # Required with type: vllm_generative_scoring; only valid with it
    label_token_ids: [9454, 2753]  # Token ids whose probabilities score each item; the score is the first one's
    item_count: 10             # Items scored against the query per request (default: 10)
```

With `data.type: synthetic`, `data.input_distribution` is sampled once for the query and once for each item, and each item is sized as vLLM tokenizes it, without special tokens; no `output_distribution` is needed. vLLM runs each item as its own engine request, so its Prometheus metrics count `item_count` requests for each HTTP request. It works with the `vllm` and `mock` server types and the `synthetic` and `mock` data generators.

With `type: sglang_generate`, requests go to SGLang's native `/generate` route as `text` plus `sampling_params` (`max_new_tokens`, `ignore_eos`), with no `model` field. Prompt and completion token counts come from the response's `meta_info`, and `meta_info.cached_tokens` is reported as cached prompt tokens. Streaming reads both the server's default cumulative chunks and the delta chunks of a server started with `--incremental-streaming-output`. Either way, the per-request report records each streamed chunk as only its new text (`response_chunks`), so every token is counted once; the raw body is kept in `response`. `response_format` and `load.lora_traffic_split` are not supported yet. It works with the `sglang` and `mock` server types and the `synthetic` and `mock` data generators.

With `type: ollama_generate` or `type: ollama_chat`, requests go to Ollama's native `/api/generate` or `/api/chat` route, with the output length as `options.num_predict`. `/api/generate` sends the prompt with `raw: true`, so the model's prompt template is not applied, as for a completion. Ollama has no `ignore_eos`, so a response can end before the requested length. Streamed responses are newline-delimited JSON, not SSE; each line's new text is timed for TTFT, TPOT and ITL, and `message.thinking`/`thinking` text counts as reasoning. Prompt and completion token counts come from the last line's `prompt_eval_count` and `eval_count`. `response_format` is not supported. These types work with the `ollama` and `mock` server types and the `synthetic` and `mock` data generators.

With `type: audio_transcription` or `type: audio_translation`, requests upload a WAV clip as `multipart/form-data` (`file` and `model` fields) to `/v1/audio/transcriptions` or `/v1/audio/translations` and parse the JSON `{"text": ...}` reply. `streaming` and `response_format` are not supported in v1. It works with the `vllm`, `sglang` and `mock` server types and with `data.type: synthetic` (using `data.multimodal.audio.durations`, no `input_distribution` or `output_distribution` required) or `data.type: mock`. Synthetic audio clips are silent 16 kHz mono PCM WAVs, so benchmarking real ASR decoding requires a future speech-file input loader. See `examples/audio/`.

With `type: vllm_generate`, requests go to vLLM's `/inference/v1/generate` route, which takes the prompt as `token_ids` and returns the generated `token_ids`, so no text is tokenized on either side. The output length and `ignore_eos` go in `sampling_params` (`max_tokens`, `ignore_eos`), with `detokenize: false`, since the response carries ids only. Output tokens are the returned ids, counted. A response whose `usage` counts completion tokens but that returns no ids fails with `TokenIdsMissingError`. A streamed response gets one token time per returned id, as with `return_token_ids` (see [token ids from the server](metrics.md#token-ids-from-the-server)). Prompt tokens are the server's `usage.prompt_tokens`, or the number of ids sent when the response carries no `usage`. vLLM serves the route when started with `--enable-scale-out` or `--tokens-only`. `response_format`, `return_token_ids` and `data.use_chat_template` are not supported. It works with the `vllm` and `mock` server types and the `random` and `shared_prefix` data generators, which send the ids they draw as the prompt, with no BOS or chat template added: `shared_prefix` sends a group's prefix ids, then the question's ids, and keeps multi-turn sessions in ids (see below). Its `multimodal` block is not supported with this type. The route rejects an empty `token_ids` list, so `random` refuses to start when any input length is 0. No text is encoded or decoded per request, but a tokenizer is still loaded at startup: both generators draw the ids from its vocabulary, leaving out its special tokens, and the `vllm` server type loads one from `tokenizer.pretrained_model_name_or_path`, or else from the served model name. With the `mock` server type, or a served model name the tokenizer cannot load under (an alias), set `tokenizer.pretrained_model_name_or_path`. `data.type: mock` is not supported: it has no tokenizer, so it could only send fixed ids, which can be outside the served model's vocabulary.

For asynchronous enqueue endpoints that return HTTP `202 Accepted` with a request ID and serve the terminal completion on a status endpoint (for example, the `llm-d` Coordinator async-broker), configure `async_polling` with `streaming: false`:

```yaml
api:
  type: chat
  streaming: false
  headers:
    x-llm-d-async-mode: enqueue
    x-llm-d-tenant: batch
  async_polling:
    poll_url_template: /v1/requests/{id}  # Relative path (joined to server.base_url) containing {id}
    id_json_field: id                     # Dot-separated JSON field in the 202 body
    poll_interval_sec: 0.5                # Delay between GET polls while the server returns 202
```

While the server responds `202`, the client polls `poll_url_template` until a terminal `200` (parsed as a standard response), non-`200`/`202` HTTP error (recorded without re-POSTing), or `load.request_timeout` (including one final poll at the deadline). End-to-end request latency spans from initial enqueue dispatch to the terminal poll response; because the first poll fires after `poll_interval_sec` and completions are observed on the next poll, measured latency can read up to `poll_interval_sec` higher than server completion, and polling adds roughly `pending_requests / poll_interval_sec` GET requests per second to the gateway. `api.async_polling` is experimental: its config keys may change until [#800](https://github.com/kubernetes-sigs/inference-perf/issues/800) and [#909](https://github.com/kubernetes-sigs/inference-perf/issues/909) settle where async transport and delivery options live.

### Data Generation

Configures the test data generation methodology:

```yaml
data:
  type: mock|shareGPT|synthetic|random|shared_prefix|cnn_dailymail|billsum_conversations|infinity_instruct|otel_trace_replay|visionarena # Data generation type
  path: ./data/shareGPT/ShareGPT_V3_unfiltered_cleaned_split.json # Local dataset: a .json file or a directory of .json files. Optional for shareGPT and cnn_dailymail, required for billsum_conversations and infinity_instruct
  load_timeout: 300.0                                  # Dataset loading deadline (seconds); null disables
  input_distribution:                                 # For synthetic/random types
    min: 10                                           # Minimum prompt length (tokens)
    max: 100                                          # Maximum prompt length
    mean: 50                                          # Average length
    std_dev: 10                                       # Standard deviation
    total_count: 100                                  # Total prompts to generate
  output_distribution:                                # Same structure as input_distribution
    min: 10
    max: 100
    mean: 50
    std_dev: 10
    total_count: 100
  # Alternatively (synthetic/random only), either field takes an expression
  # string (see expressions.md). The expression owns its value range: nothing is clamped or rounded,
  # so a continuous distribution goes under floor(...).
  # output_distribution: "1 + floor(LogNormal(5.0, 0.5))"
  # output_distribution: "100 + floor(Uniform(0, 400))"
  shared_prefix:              # For shared_prefix type
    num_groups: 10            # Number of shared prefix groups
    num_prompts_per_group: 10 # Unique questions per group
    system_prompt_len: 100    # Shared prefix length (tokens)
    question_len: 50          # Default question length (tokens), used when question_distribution is absent
    output_len: 50            # Default output length (tokens), used when output_distribution is absent
    max_model_len: 225000     # Optional multi-turn context ceiling; defaults to 225000, matching conversation_replay
    # system_prompt_len, question_len, and output_len also accept an inline
    # distribution or an expression string (see expressions.md), e.g. question_len: "floor(Max(Normal(50, 10), 1))"
    question_distribution:    # Optional: distribution for question lengths (overrides question_len)
      min: 10
      max: 1024
      mean: 50
      std_dev: 5
    output_distribution:      # Optional: distribution for output lengths (overrides output_len)
      min: 10
      max: 1024
      mean: 50
      std_dev: 5
```

ShareGPT downloads and caches the original
`anon8231489123/ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json`
file within `data.load_timeout`, then reads it incrementally from disk without
changing its record order or startup priming. Local `.json` files (JSON arrays or
JSON Lines) use the same incremental reader. Each pass reopens the file instead
of retaining decoded records, so memory is bounded by the read buffer and
individual records. Repeat passes and later runs reuse the Hugging Face cache;
request generation does not depend on a network connection staying open between
stages. Parsed turns remain JSON objects, allowing Chat and Anthropic Messages
to consume the default dataset as well as Completion.

`data.load_timeout` bounds Hub dataset initialization for ShareGPT, CNN/DailyMail,
VisionArena, and OTel trace replay (300 seconds by default). For ShareGPT and
CNN/DailyMail, this includes loading and reading the first row, when streaming
downloads begin. For VisionArena, it includes building the entire startup row pool.
For OTel, it bounds the non-streaming `load_dataset()` call. Later streaming
iteration and local JSON streaming loaders have no deadline.

The value must be positive and finite; YAML `null` disables the deadline. The
`--data.load_timeout` CLI flag accepts a number, not `null`. Increase the timeout
for large datasets or slow connections. A timed-out loader runs in a daemon thread
and cannot be cancelled. As with tokenizer loading, the deadline applies to waits
that release the GIL, such as network and file I/O.

**Note:** For `otel_trace_replay` type, see the [OpenTelemetry Trace Replay](#opentelemetry-trace-replay) section for complete configuration details.

With `enable_multi_turn_chat`, a shared-prefix `output_len` must leave room for a prompt within `max_model_len`. An expression needs a finite upper bound for that check (see [Value ranges](./expressions.md#value-ranges)): `floor(Min(Max(Normal(50, 10), 1), 99))` fits a 300-token context, `floor(Max(Normal(50, 10), 1))`, unbounded above, is rejected.

With `api.type: vllm_generate`, a session is kept in token ids. A turn sends the session's ids so far, then its own question ids; when it completes, its own ids and the ids the server generated join the session. So turn N+1 sends exactly the ids turn N sent, then the ids generated for turn N, then its own: the server reads again exactly the ids it read and generated on turn N, with nothing decoded and re-tokenized in between. When a turn's ids and its `max_tokens` do not fit `max_model_len`, the oldest turns leave the session; the shared prefix and the turn's own ids are not cut. A turn that fails leaves the session as it was.

<!-- checked-example -->
```yaml
data:
  type: shared_prefix
  shared_prefix:
    num_groups: 2
    num_prompts_per_group: 4
    enable_multi_turn_chat: true
    max_model_len: 300
    output_len: "floor(Min(Max(Normal(50, 10), 1), 99))"
```

#### Multimodal Data Generation

For VLMs, the `synthetic` and `shared_prefix` data types accept an optional `multimodal` block that produces images, videos, and/or audio alongside the text prompt:

```yaml
data:
  type: synthetic
  input_distribution: { ... }
  output_distribution: { ... }
  multimodal:
    image:
      count: { type: uniform, min: 1, max: 2, mean: 1.5 }  # items per request
      insertion_point: 0.0                                  # 0=prefix, 1=suffix, or a Distribution
      resolutions:                                          # AnyResolution or list of weighted resolutions
        - resolution: "1080p"
          weight: 0.8
        - resolution: "4k"
          weight: 0.2
    video:
      count: { type: fixed, min: 1, max: 1, mean: 1 }
      insertion_point: 1.0
      profiles:                                             # (resolution, frames) tuples
        - profile: { resolution: "720p", frames: 32 }
          weight: 1.0
    audio:
      count: { type: fixed, min: 1, max: 1, mean: 1 }
      insertion_point: 0.5
      durations:
        - duration: 5.0
          weight: 1.0
```

An `insertion_point` distribution samples positions as fractions of the prompt.
Its `min` and `max` must be within `[0, 1]`; for distributions other than
`uniform`, `mean` must also be within those bounds. For example,
`{ type: fixed, min: 0, max: 1, mean: 0.5 }` places media in the middle, just like
`insertion_point: 0.5`. A `uniform` distribution with `min: 0, max: 1` samples
throughout the prompt. Token and media count distributions continue to produce
integers.

`count` and `insertion_point` also take [expression](./expressions.md) strings. An `insertion_point`
expression must be provably within `[0, 1]` (see [Value ranges](./expressions.md#value-ranges)); bound
one that isn't with `Min(Max(..., 0), 1)`.

<!-- checked-example -->
```yaml
data:
  type: synthetic
  input_distribution: "floor(Min(Max(LogNormal(6, 0.5), 1), 4096))"
  output_distribution: "floor(Uniform(64, 256))"
  multimodal:
    image:
      count: "Poisson(2)"
      insertion_point: "Beta(2, 5)"
```

| Rejected insertion_point | Why |
| --- | --- |
| `Normal(0.5, 0.1)` | Unbounded, so not provably within [0, 1]. |
| `Uniform(0, 2)` | Can reach 2. |

The reportgen output adds `throughput.{images,videos,audios}_per_sec`, `request_size_bytes`, and per-modality distribution blocks (`image.{count,pixels,bytes,aspect_ratio}`, `video.{count,frames,pixels,bytes,aspect_ratio,seconds}`, `audio.{count,seconds,bytes}`) to `summary_lifecycle_metrics.json`. A field the client never measured, such as the size of media sent as a URL, is left out of its distribution rather than counted as 0. Media a response returns is reported the same way under `output_image`, `output_video`, `output_audio` and `throughput.output_{images,videos,audios}_per_sec`, present only when some response returned media. The same counts and sizes are exported on `/metrics`, see [runtime_metrics.md](runtime_metrics.md).

##### Wire formats

- **Images** are PNG by default. Set `image.representation: jpeg` for
  JPEG-encoded payloads (smaller, lossy) — useful when the target VLM
  expects JPEG or when you want wire-size closer to real client traffic.
- **Videos** carry one `video.representation` value:
  - `mp4` (default): one `video_url` block carrying an MP4 blob.
  - `png_frames`: emit `frames` × PNG `image_url` blocks at one insertion
    point. No server-side MP4 decode dependency; useful for prefix-cache
    benchmarks.
  - `jpeg_frames`: same as `png_frames` but with JPEG-encoded frames —
    smaller wire payload, matches client pipelines that pre-extract and
    JPEG-compress frames before sending to the model server.
- **Audio** is 16-bit mono WAV at 16 kHz (not configurable today).

##### Picking values

Multimodal config is passed to the model server **as-is** with no model-aware validation, so the right starting point is the model's spec sheet.

- **Per-request media count** — align with vLLM's `--limit-mm-per-prompt` (e.g. `image=4,video=2,audio=2`). Sending more items than the server allows fails at the wire and shows up in the lifecycle report's `failures` count.
- **Image resolutions** — stay within the vision encoder's pixel cap (Qwen2-VL `min_pixels`/`max_pixels`, LLaVA fixed 336/672, Pixtral tile caps, etc.). Above-cap images get downsized server-side, which means reported `pixels`/`bytes` reflect what was *sent*, not what the model processed.
- **Video frames** — most VLMs sample to a fixed `num_frames` budget (often 8/16/32). Sending more frames than the server samples wastes wire bytes without changing the workload the model sees. If the server doesn't accept `video_url` at all, switch to `representation: frames`.
- **Audio durations** — most audio-capable models cap clips around 30 s (Qwen2-Audio, Whisper-style chunking). Longer clips fail or get truncated.
- **Effective context length** — images and audio consume context tokens. Large media plus a long text prompt can exceed `--max-model-len` and fail.

When in doubt: start small, watch the `failures` count in the report, and ramp up resolutions/counts/durations once the success path is solid. There is no portable API across vLLM / SGLang / TGI to query these limits at runtime; a per-model capability registry that validates the multimodal config at load time is tracked as future work.

### Load Configuration

Defines the benchmarking load pattern:

```yaml
load:
  type: constant|poisson|concurrent|trace_session_replay|batch # Load pattern type (`poisson` is deprecated; use request_interval: "Exponential(<rate>)")
  interval: 1.0                     # Seconds between request batches
  stages:                           # Load progression stages
    - rate: 1                       # Requests per second (CONSTANT or POISSON LOADS); a number, or an expression over stage seconds t such as "10 + 5*sin(2*pi*t/60)" (the stage sends the rate integrated over its window, and reports carry the mean), with load.type left out for an expression
      request_interval: "Exponential(1)" # Alternative to rate: seconds between consecutive requests, a number or a distribution, which may vary with stage seconds t; works with load.type: constant or omitted (rejected under poisson/trace_replay)
      duration: 30                  # Seconds to maintain this rate (CONSTANT or POISSON LOADS)
      stop_condition: "t >= 30"     # Alternative to duration (duration: N means "t >= N"): stop admitting requests once this holds, t = stage seconds; may read measured terms, see Stop Conditions (CONSTANT or POISSON LOADS)
      concurrency_level: 3          # Level of concurrency/number of worker threads (CONCURRENT LOADS, defaults to num_conversations for conversation_replay)
      num_requests: 40              # Number of requests to be processed by concurrency_level worker threads (CONCURRENT LOADS)
  num_workers: 4                    # Concurrent worker threads (default: cgroup-aware CPU count: min(CPU affinity, cgroup CPU quota when present, host CPUs))
  worker_max_concurrency: 10        # Max concurrent requests per worker
  worker_max_tcp_connections: 2500  # Max TCP connections per worker
  request_timeout: 900              # Optional: per-request timeout in seconds (applies per attempt)
  request_retries: 0                # Optional: extra attempts for faults before response headers (default: 0, no retry)
  request_retry_backoff_sec: 0.5    # Optional: base backoff before the first retry, doubled + jittered per attempt
  base_seed: 12345                  # Optional: base random seed for reproducibility (default: current time in ms)
  lora_traffic_split:               # Optional: MultiLoRA traffic splitting
    - name: adapter_1               # LoRA adapter name
      split: 0.5                    # Traffic weight (must sum to 1.0)
    - name: adapter_2
      split: 0.5
  traffic_classes:                  # Optional: weighted per-request headers and metric labels
    - weight: 0.2                   # Relative sampling weight (positive, finite)
      headers:                      # Optional: HTTP headers applied to sampled requests
        x-llm-d-tenant: premium
        x-llm-d-request-timeout-seconds: "30"
      labels:                       # Optional: metric labels for --analyze-group-by-labels
        tenant: premium
    - weight: 0.8
      headers:
        x-llm-d-tenant: batch
        x-llm-d-request-timeout-seconds: "300"
      labels:
        tenant: batch
```

**Note:** `trace_session_replay` load type has different stage parameters. See [OpenTelemetry Trace Replay](#opentelemetry-trace-replay) for configuration details. So does `batch`; see [Batch Load](#batch-load).

#### Rate Expressions

A stage's `rate` is a number, spaced as `load.type` says (constant or poisson), or an [expression](./expressions.md), used with `load.type: constant` (the default) or with `load.type` omitted. An expression may vary with stage time `t` and need not mention it: `"2 + 3"` is a rate of 5. The stage sends the rate integrated over its window, and reports carry the mean rate (averaged over the elapsed prefix if a stop condition, timeout, circuit breaker, or signal ends the stage early). Time-varying rates are integrated numerically on a 0.01 s grid (capped at 1,000,000 points, logging a warning if a stage past 10,000 s widens the step), with one-sided samples around `Piecewise` and `Heaviside` breakpoints so step edges stay sharp. The request count is the area under the rate over the stage, rounded down, with a small tolerance so that an expression whose area works out to 50 sends 50 and not 49. A number schedules exactly as it always has.

<!-- checked-example -->
```yaml
load:
  stages:
  - rate: "Min(5 + t/2, 40)"         # ramp to 40 req/s, then hold
    stop_condition: "t >= 120"
  - rate: "10 + 5*sin(2*pi*t/60)"    # one full cycle around 10 req/s
    duration: 60
```

| Rate | Window (s) | Requests | Mean req/s |
| --- | --- | --- | --- |
| `10` | 60 | 600 | 10.00 |
| `2 + 3` | 60 | 300 | 5.00 |
| `5 + t/2` | 60 | 1200 | 20.00 |
| `Min(5 + t/2, 40)` | 120 | 3575 | 29.79 |
| `10 + 5*sin(2*pi*t/60)` | 60 | 600 | 10.00 |
| `2 + 18*Heaviside(t - 30)` | 60 | 660 | 11.00 |
| `Piecewise((2, t < 30), (20, True))` | 60 | 660 | 11.00 |
| `40*exp(-t/30)` | 90 | 1140 | 12.67 |
| `Max(0, 20 - t/3)` | 90 | 600 | 6.67 |
| `0` | 60 | 0 | 0.00 |
| `Max(0, -t)` | 60 | 0 | 0.00 |
| `2**(t/10)` | 60 | 908 | 15.15 |

A rate expression is sent at exact times, with no randomness: request 1 goes out when the area under the rate reaches 1, request 2 when it reaches 2, and so on, so the same config gives the same send times on every run. This holds for a constant expression too: `rate: "10"` over 60 s sends at 0.1 s, 0.2 s and on to 60.0 s. A numeric rate under `load.type: constant` is different: `rate: 10` sends the same exact count, with its requests spread at random inside the window. Random arrivals are written with [`request_interval`](#request-interval).

| Rate expression | Window (s) | First three sends (s) | Last send (s) |
| --- | --- | --- | --- |
| `10` | 60 | 0.100, 0.200, 0.300 | 60.000 |
| `2 + 3` | 60 | 0.200, 0.400, 0.600 | 60.000 |
| `t` | 10 | 1.414, 2.000, 2.449 | 10.000 |
| `5 + t/2` | 60 | 0.198, 0.392, 0.583 | 60.000 |

`load.type: constant` (the default) and omitting `load.type` are both accepted alongside a rate expression. `load.type: poisson` and `load.type: trace_replay` are rejected when any stage uses a rate expression. Poisson arrivals are written as [`request_interval: "Exponential(<rate>)"`](#request-interval).

A rate of zero is legal, as a number or as an expression. A stage whose rate is zero for the whole stage sends zero requests, lasts its `duration` or `stop_condition` and reports a count of 0, so it works as a pause between two stages. A warning says the stage sends nothing, and why, when the config loads and when the stage runs. A rate expression that decays to zero before the end of the stage, such as `Max(0, 20 - t/3)`, sends nothing during its quiet tail and still holds the stage open until its `duration` or `stop_condition`. A rate above zero that adds up to less than one request, such as `0.1` for 5 s, is treated the same way: the stage sends nothing, lasts its window, reports a count of 0 and logs a warning. A rate that is negative anywhere in the stage is rejected.

| Rejected rate | Why |
| --- | --- |
| `10 - t` | Goes negative during a 60s stage. |
| `Normal(10, 1)` | Random. A rate is never random. Random arrivals go in `request_interval`. |
| `requests/10` | `requests` is not a known symbol. |
| `-1` | Negative. |

Under `load.type: trace_replay` the trace sets when each request is sent, so a rate expression is rejected there too.

#### Request interval

A stage may set `request_interval` instead of `rate`: the gap, in seconds, between one request and the next, as a number or an [expression](./expressions.md) that may draw from a distribution and may vary with stage time `t`. The gap distribution is the arrival process, so `load.type: constant` (the default) and omitting `load.type` are both accepted, while `load.type: poisson` and `load.type: trace_replay` are rejected. `load.type: poisson` is deprecated: `request_interval: "Exponential(r)"` is a Poisson process at `r` requests per second, and a number is the evenly spaced stimulus the constant type only approximates. Note when migrating from `load.type: poisson`: with workers enabled (`num_workers > 0`), `load.type: poisson` sends a fixed `int(rate * duration)` requests and lets the final send time drift, whereas `request_interval: "Exponential(r)"` fixes the stage window to `duration` and lets the request count vary.

<!-- checked-example -->
```yaml
load:
  stages:
  - request_interval: 0.1                    # one request every 100ms, exactly
    duration: 60
  - request_interval: "Exponential(10)"      # Poisson arrivals, 10 per second on average
    duration: 60
  - request_interval: "Gamma(0.25, 0.4)"     # the same average, arriving in bursts
    stop_condition: "t >= 60"
  - request_interval: "1/(10 + 5*sin(2*pi*t/60))"   # evenly spaced along one cycle around 10 per second
    duration: 60
  - request_interval: "Exponential(5 + t/10)"       # Poisson-like arrivals that speed up from 5 to 11 per second
    duration: 60
```

| Request interval | Mean gap (s) | Spread / mean | Arrivals |
| --- | --- | --- | --- |
| `0.1` | 0.10 | 0.00 | Evenly spaced, 10 per second. |
| `Exponential(10)` | 0.10 | 1.00 | Poisson process, 10 per second. |
| `Gamma(0.25, 0.4)` | 0.10 | 2.00 | 10 per second in bursts: twice the spread of Poisson. |
| `Gamma(4, 0.025)` | 0.10 | 0.50 | 10 per second, steadier than Poisson. |
| `Uniform(0.05, 0.15)` | 0.10 | 0.29 | 10 per second with bounded jitter: no gap outside 50 to 150 ms. |
| `0.05 + Exponential(20)` | 0.10 | 0.50 | Poisson with a 50 ms floor: never two requests closer than that. |
| `LogNormal(-2.55, 0.7)` | 0.10 | 0.79 | 10 per second with a long tail: most gaps short, a few long. |

The stage sends however many requests fit in its window, so the count is not known from the config when the gap is random. Random arrival schedules are seeded deterministically from `load.base_seed` and the stage index, and are kept across the run so the count read at startup matches what the stage dispatches. Reports carry `request_interval` alongside the nominal `requested_rate` whenever a nominal rate is defined (`1 / gap` for a constant gap, the mean of `1 / gap` over the stage window for a deterministic gap over `t`, and `1 / mean` for a time-free random gap whose mean is known), next to the measured `achieved_rate`; `requested_rate` is omitted only when no nominal rate exists (nonlinear or time-varying random gaps). A number is exact: `0.1` over 60 s is 600 requests.

| Rejected request_interval | Why |
| --- | --- |
| `Normal(0.1, 0.05)` | Can go negative. Add `Max(0, ...)` or pick a nonnegative distribution. |
| `0.1*t` | Zero at `t = 0`. A zero gap is an infinite rate. |
| `t - 5` | Negative before `t = 5`. |
| `0` | Not positive. |
| `Exponential(1e9)` | Over ten million requests in 60 s. |
| `Exponential(t)` | The rate of the exponential is 0 at `t = 0`, which is not a valid rate. |
| `Exponential(10 - t)` | The rate of the exponential reaches 0 at `t = 10` and is negative after. |
| `Pareto(1 + t, 1)` | A Pareto with `alpha` at or below 1 has no finite mean, so the mean gap is not finite. |

##### A gap that is not random is a rate

A `request_interval` with no distribution in it is the rate `1 / request_interval`, and its requests are placed the way a rate's request count is worked out: request 1 goes out when the area under that rate reaches 1, request 2 when it reaches 2, and so on. For a number this is the even spacing above. With `t` it is even spacing along the curve: `"1/t"` is the rate `t`, so its first request goes out at 1.41 s and a 10 s stage sends 50.

| Request interval over t | Window (s) | Requests | First request (s) |
| --- | --- | --- | --- |
| `0.1` | 60 | 600 | 0.10 |
| `1/t` | 10 | 50 | 1.41 |
| `0.1 + t/100` | 10 | 69 | 0.10 |
| `1/(10 + 5*sin(2*pi*t/60))` | 60 | 600 | 0.10 |
| `Piecewise((oo, t < 5), (0.1, True))` | 10 | 50 | 5.10 |
| `oo` | 60 | 0 | none |
| `100` | 60 | 0 | none |

An infinite gap (`oo`) is a rate of zero and is legal anywhere in the stage, so `Piecewise((oo, t < 5), (0.1, True))` pauses for 5 s and then sends every 100 ms. A stage that sends nothing, because its gap is infinite for the whole stage or longer than the stage, loads, lasts its `duration` or `stop_condition`, reports a count of 0 and logs a warning that says why, as a [rate of zero](#rate-expressions) does. A stage whose final send precedes `duration` (such as a `Piecewise` gap that switches to `oo` before the end) still holds the stage open until its `duration` or `stop_condition`. A gap that is zero or negative anywhere in the stage is rejected. Zero is looked for on the integration grid (every 10 ms plus one-sided samples and midpoints around `Piecewise` and `Heaviside` breakpoints).

A rate expression is placed the same way, so `request_interval: "1/t"` and `rate: "t"` send at the same times, and so do `request_interval: 0.1` and `rate: "10"`. The numeric `rate: 10` under `load.type: constant` sends the same count but not at the same times: it adds random jitter to its spacing.

##### A random gap that varies with t

When a distribution's parameters mention `t`, the randomness of each gap is drawn once and the gap is then used up along the curve. The request goes out when the area under `1 / gap` since the request before it reaches 1, with the gap read from the distribution as it is at each moment. So a gap runs down faster while the rate is high and slower while it is low, and a gap that starts while the rate is near zero does not hold the stage back once the rate has climbed. `Exponential(r)` with `r` an expression of `t` is a Poisson process of rate `r`: over 30 s, `Exponential(0.1 + t)` sends 453 requests on average, the area under `0.1 + t`, where `rate: "0.1 + t"` sends exactly 453. A distribution whose size alone follows the curve, such as `Gamma(4, 0.025/(1 + t/60))`, keeps its shape and so its burstiness while its mean gap follows the curve. With no `t` in it a random gap is unchanged: the gaps are the draws.

| Random request interval over t | Curve (req/s) | Window (s) | Mean requests | Area under the curve |
| --- | --- | --- | --- | --- |
| `Exponential(0.1 + t)` | `0.1 + t` | 30 | 453 | 453 |
| `Exponential(5 + t/10)` | `5 + t/10` | 60 | 480 | 480 |
| `Exponential(30.1 - t)` | `30.1 - t` | 30 | 453 | 453 |

| Distribution | May vary with `t` |
| --- | --- |
| `Exponential(rate)` | `rate` |
| `Gamma(shape, scale)` | `scale` only |
| `Normal(mean, std)`, `LogNormal(mean, std)` | both |
| `Uniform(left, right)` | both |
| `Weibull(scale, shape)` | both |
| `Pareto(minimum, alpha)` | both |
| `Beta`, `Poisson`, `Binomial`, `Geometric`, `DiscreteUniform` | nothing |

A parameter can follow the curve only where one draw can be read again under new parameters: an `Exponential(r)` draw is an `Exponential(1)` draw divided by `r`, so the same draw is a shorter gap at a higher rate. A gamma's shape has no such form, so it must be a constant. A distribution that cannot take `t` can still sit next to it: `Poisson(3)/(10 + t)` is allowed.

When the config loads, each distribution is checked over the whole stage window (`duration`, or the deadline of `stop_condition`): its parameters must be finite and valid, its mean must be finite and the gap must not go negative. A failure names the parameter and a `t` at which it fails. A load that pauses or starts from zero cannot be written this way, since a rate of 0 is not a valid exponential: write it with `rate`, which may be zero. A gap that is finite but longer than the stage is not an error. The stage sends fewer requests, or none, with the warning above.

#### Stop Conditions

A constant or Poisson stage ends after exactly one of `duration` (seconds) or `stop_condition`, a condition over stage time `t`. `duration: N` means `stop_condition: "t >= N"`, and existing configs are unchanged. The condition is solved when the config loads, so the stage ends at an exact time, fractional seconds included. See [Conditions](./expressions.md#conditions) for what a condition may contain and what is rejected.

<!-- checked-example -->
```yaml
load:
  type: constant
  stages:
  - rate: 5
    duration: 30                              # ends at 30s
  - rate: 20
    stop_condition: "t > 90.5"                # ends at 90.5s
  - rate: 40
    stop_condition: "(t >= 300) | (t >= 60)"  # whichever first: 60s
```

A condition can also read what the stage measures: window functions over finished requests such as `quantile_over_time(0.99, ttft[30s])` or `avg_over_last(error, 100)`, and the signals `completed`, `errors`, `in_flight`, `queued` and `since_last_completion`. A signal can be narrowed by a label, `completed{status="failure"}`, and a count can be read as it was earlier, `completed offset 60s`. **Series use short names:** `ttft`, not the report's `time_to_first_token`. See [Measured terms](./expressions.md#measured-terms) for the full list and the rules. A condition must still end on time alone, so a measured term only ever ends a stage before its deadline.

The condition is evaluated on every finished request, and once a second while none finish, so a stalled server still ends the stage. The object form adds `hold`, the number of consecutive evaluations the condition must hold on before it ends the stage. A string holds once.

<!-- checked-example -->
```yaml
load:
  type: constant
  stages:
  - rate: 20
    stop_condition: "(t >= 300) | (errors >= 10)"   # the tenth failure ends it; 300s at the latest
  - rate: 40
    stop_condition:
      condition: "((t >= 30) & (quantile_over_time(0.99, ttft[30s]) > 2)) | (t >= 600)"   # after 30s, once p99 TTFT over the last 30s exceeds 2s
      hold: 3                                                                              # on 3 consecutive evaluations
  - rate: 10
    stop_condition: "(t >= 600) | ((in_flight > 0) & (since_last_completion > 30))"   # nothing has finished for 30s
  - rate: 20
    stop_condition: "(t >= 300) | (avg_over_last(error, 20) >= 1)"   # fail fast once 20 straight requests fail
```

The last example is useful for catching misconfigurations such as wrong credentials early; when running against a cold-starting server with `server.wait_for: reachable` or `none`, guard it with a warmup window (for example `(t >= 60) & (avg_over_last(error, 20) >= 1)`) so startup 503s do not abort the stage.

A stage ended this way is COMPLETED. The load generator logs the stage second the condition held at and the value of each term it read, and records `stop_condition_met_at` on `StageRuntimeInfo`, with `stop_condition_met_by` set to `stop_condition`. Under multiprocess load generation, requests still queued after that point are reported as dropped.

Several criteria in one `|` expression share one `hold`, and the log does not say which of them fired. `stop_conditions` takes a list of named conditions instead, each with its own `hold`, in place of `stop_condition`. `duration` is then optional and is the stage's ceiling. Without it, at least one entry must hold on time alone (e.g. `t >= 600`), and the earliest such time is the deadline. An entry over measured terms alone, such as `errors >= 10`, is valid, since the deadline ends the stage anyway. Every entry is evaluated on every evaluation. The first to hold on `hold` consecutive evaluations ends the stage; on the same evaluation the earlier entry in the list wins. Its name is logged and recorded as `stop_condition_met_by`. Names must be unique within a stage, and each is a letter or digit followed by letters, digits, `_`, `.` or `-`. `duration`, `stop_condition`, `failed`, `timed_out` and `interrupted` are reserved: `inference_perf_stage_stops_total` counts each stage that ends under a `reason` label, which is the entry's name, `stop_condition` for a single `stop_condition`, `duration` for a stage that runs to its deadline, or the lowercase status of a stage that ends abnormally. A deadline that comes from a time-only entry, such as `name: cap` with `condition: "t >= 120"`, still records `reason="duration"`, not that entry's name.

<!-- checked-example -->
```yaml
load:
  type: constant
  stages:
  - rate: 40
    duration: 600                     # the ceiling
    stop_conditions:
    - name: ttft_slo_breach
      condition: "(t >= 30) & (quantile_over_time(0.99, ttft[30s]) > 2)"
      hold: 3                         # debounce the windowed quantile
    - name: stall_detected
      condition: "(in_flight > 0) & (since_last_completion > 30)"
    - name: error_limit
      condition: "errors >= 10"
```

A `trace_session_replay` stage takes `stop_condition` too, in place of `duration` or `num_sessions`. At most one of the three is set. Reaching the condition stops admitting sessions and ends the stage COMPLETED, and sessions still running are recorded as truncated, the same as at a `duration` deadline. `_over_sent` windows are rejected on these stages, since a session's events are sent as the requests they wait on finish, not in the order they are queued.

<!-- checked-example -->
```yaml
load:
  type: trace_session_replay
  stages:
  - concurrent_sessions: 16
    stop_condition: "(t >= 1800) | (errors >= 10)"   # the tenth failure ends it, 1800s at the latest
```

Under `load.type: trace_replay` the trace sets when each request is sent, so `stop_condition` is rejected there.

#### Traffic Classes

`load.traffic_classes` samples one class per request by relative `weight` and attaches its correlated
`headers` and `labels` to the request.

<!-- checked-example -->
```yaml
load:
  base_seed: 12345
  traffic_classes:
    - weight: 0.2
      headers:
        x-llm-d-tenant: premium
        x-llm-d-request-timeout-seconds: "30"
      labels:
        tenant: premium
    - weight: 0.8
      headers:
        x-llm-d-tenant: batch
        x-llm-d-request-timeout-seconds: "300"
      labels:
        tenant: batch
```

- **Sampling & determinism:** Weights are relative (any positive finite floats; they do not need to sum to `1.0`).
  Sampling uses a dedicated PRNG seeded from `load.base_seed` in the load generator so the same seed assigns the same
  sequence of traffic classes regardless of `num_workers`.
- **Header precedence:** Static `api.headers` < sampled `traffic_classes[].headers` < per-request headers emitted by a
  data generator or trace (for example OTel trace replay), with case-insensitive override. Header values in
  `traffic_classes[].headers` are subject to the same credential redaction as `api.headers` across startup logs,
  saved reports, and reload validation (see [Credentials](#credentials)).
- **Label precedence & grouping:** Sampled `traffic_classes[].labels` < per-request labels emitted by a data generator
  or trace. Labels are recorded in `per_request_lifecycle_metrics.json` (`info.labels`) and work directly with
  `--analyze-group-by-labels` (for example `--analyze-group-by-labels tenant`) to slice latency, throughput, and
  per-class SLO attainment / goodput (including headers matched by `api.slo_request_latency_header`).

#### Concurrency Expressions

`concurrency_level` on a concurrent stage takes an integer, or an [expression](expressions.md) of stage time `t` that sets the level over the stage. A level is a whole number, so the expression says how it is rounded: `floor(...)` never runs more requests at once than the line gives, `ceiling(...)` never fewer, and `floor(... + 1/2)` rounds to the nearest. A step function whose steps are whole numbers, such as `Piecewise((8, t < 60), (32, True))`, needs no rounding.

<!-- checked-example -->
```yaml
load:
  type: concurrent
  stages:
    - num_requests: 2000
      concurrency_level: "floor(Min(1 + t/6, 64))"  # 1, one more every 6s, 64 from t=378 on
```

Checked when the config loads:

- The line under `floor` or `ceiling` is [piecewise linear](expressions.md#piecewise-linear-expressions) in `t`, so every time the level changes is exact. The rounding wraps the whole expression.
- Without a rounding, every step is a whole number.
- The level is at least 1 at every `t`.
- It is bounded above. A concurrent stage runs until `num_requests` finish, so there is no end time to bound `t`. Cap a ramp with `Min(...)`.

| Concurrency level | Start | Peak |
| --- | --- | --- |
| `12` | 12 | 12 |
| `floor(Min(1 + t/6, 64))` | 1 | 64 |
| `ceiling(Min(0.5 + t/6, 64))` | 1 | 64 |
| `Piecewise((8, t < 60), (32, True))` | 8 | 32 |
| `floor(Max(1, Min(t/2, 120 - t/2)))` | 1 | 59 |
| `4 * (1 + Heaviside(t - 30) + Heaviside(t - 60))` | 4 | 12 |
| `floor(Min(1 + t, 2.5))` | 1 | 2 |
| `floor(Min(1 + t, 2.5) + 1/2)` | 1 | 3 |

| Rejected concurrency level | Why |
| --- | --- |
| `floor(1 + t)` | Grows without limit. Cap it: `floor(Min(1 + t, 64))`. |
| `floor(Max(0.5, 10 - t))` | Falls below 1 at `t = 9`. |
| `Min(1 + t/6, 64)` | Not whole numbers. Say how to round: `floor(Min(1 + t/6, 64))`. |
| `floor(Min(1 + t**2, 64))` | Not piecewise linear. |
| `1 + floor(Min(t, 10))` | A rounding inside the expression, not around it. |
| `Normal(32, 4)` | Random. |

How the level is applied:

- `t = 0` is when the stage's first request is scheduled. A stage can finish before the expression reaches its peak.
- Raising the level takes effect at once. Lowering it never cancels a request: new requests wait until enough in-flight ones finish, so how fast delivered concurrency follows a fall depends on request latency.
- The level is split across workers as an integer level is. While the level is below `num_workers`, some workers sit idle. For data generators that pin requests to workers (`conversation_replay`, and `shared_prefix` with `enable_multi_turn_chat: true`), routing and permit distribution are capped at the schedule's minimum level for the whole stage so a mid-stage drop never strands pinned requests on a worker at limit 0; start the schedule at or above `num_workers` to spread a ramp across all workers.
- In the stage report, a constant concurrency stage records `load_summary.concurrency`, while a varying concurrency stage records `load_summary.peak_concurrency` and `load_summary.concurrency_expression` (and omits `load_summary.concurrency`).

#### Retrying Transport Faults

`request_retries` re-sends a request that fails **before response headers were obtained** —
a refused connection, a reset, or a connection dropped from the pool. It defaults to `0`,
preserving the historical behavior of failing on the first fault.

What is retried:

| Fault | Retried | Why |
|---|---|---|
| Connection refused, reset, dropped from pool | Yes | Nothing was measured on the client side; these recover |
| Anything after a response was established | No | Re-sending could mix or discard token-level measurements and duplicate server work |
| Timeout | No | A real measurement of a slow server, and `request_timeout` applies per attempt |
| Rejected certificate, fingerprint mismatch | No | Configuration errors — every attempt fails identically |

"No response headers" is not "the server did no work": the request bytes may already have
been sent. A retry is therefore bounded and backed off rather than unconditional.

**Timing.** `start_time` stays at the logical request's dispatch and is never re-stamped per
attempt, so end-to-end latency counts the failed attempt and its backoff — the workload
really did wait — and `schedule_delay`, `send_duration` and `achieved_rate` stay correct.
The cost is reported beside those numbers instead: a retried request carries
`info.retry_wasted_sec` plus a matching OTel span attribute, and the `retries` block totals
it across the run. A request that never succeeded counts its whole life as waste, since no
attempt answered.

Retry fields are omitted rather than zeroed on anything that never retried, so a run with
`request_retries: 0` — or with the knob on but no faults — produces the report JSON it
produced before retries existed.

**Costs.** `request_timeout` applies per attempt, so worst-case wall time per request
becomes `(1 + request_retries) × request_timeout` plus backoff; keep `request_retries` small
when `request_timeout` is large. Backoff starts at `request_retry_backoff_sec`, then doubles
and jitters so retries do not resynchronize into a burst.

See [Reports](otel_trace_replay.md#reports) for the `retries` block and the CLI columns.

#### Load Sweeps

Defines the preprocessing phase to determine load based on
target service saturation.

```yaml
load:
  type: constant|poisson
  interval: 15
  sweep:                        # Automatically determine saturation point of the target service and generate stages
    type: linear|geometric      # Produce a linear distribution [1.0, saturation] of rates for num_stages or geometric distribution clustered around the saturation point
    timeout: 60                 # Length of time to run load to determine saturation
    num_stages: 5               # Number of stages to generate
    stage_duration: 180         # Duration of each generated stage
    saturation_percentile: 95   # Percentile of sampled rates to select as saturation point
```

#### Batch Load

`load.type: batch` sends records through the OpenAI Batch API (`/v1/files` and `/v1/batches`), as
llm-d-batch-gateway serves it, instead of one HTTP request per record. A stage lists batch jobs, which are
submitted together. Stages run in order, and each stage starts the data over, as request stages do. The batch
load type is experimental: its config keys may change until
[#800](https://github.com/kubernetes-sigs/inference-perf/issues/800) settles where delivery modes are configured.

<!-- checked-example -->
```yaml
load:
  type: batch
  stages:
    - batches:                    # Batch jobs submitted together
        - batch_size: 1000        # Records in the batch, one input line each
          completion_window: 30m  # Sent to /v1/batches as given. Default 24h, the only window OpenAI accepts
        - batch_size: 1000
      poll_interval_sec: 5        # Seconds between status checks of each batch. Default 5
```

For each job, the run writes one input line per record, uploads the file, creates the batch, and polls it
until it is completed, failed, expired or cancelled. It then downloads the output and error files and logs
how many lines got status 200, how many failed, and how many got no answer, along with any errors the batch
reports. The line is a warning when any line failed or got no answer. A stage whose batches do not all
complete is marked failed. The run writes [batch reports](reports.md#batch-reports) instead of request lifecycle
reports, because a batch gives its lines no timings of their own.

- `api.type` must be `completion`, `chat` or `embeddings`, and `api.streaming` must be `false`.
- A line's body is the one the HTTP path would send for the record, `api.response_format` and
  `api.clean_tool_schemas` included.
- `server.type` must be an OpenAI-compatible type (`vllm`, `sglang` or `tgi`). The run sends to its base URL
  with its API key, `api.headers` and TLS files, and each line names the model a request would. A server with
  no `/v1/models`, such as llm-d-batch-gateway, needs `server.model_name` and
  `tokenizer.pretrained_model_name_or_path` set. `load.request_timeout` applies to each Batch API call,
  uploads and downloads included. Unset, aiohttp's default of 5 minutes per call applies, so raise it for
  large files.
- The Batch API calls are made from the main process, so `num_workers` and `worker_max_concurrency` do not
  apply (though `worker_max_concurrency: 0` is rejected for `batch`). `sweep`, `lora_traffic_split` and
  `traffic_classes` are not supported.
- A job that fails, for example on a refused call or a dropped connection, fails its stage, and the other
  jobs and stages go on. Polls are not retried, so one failed poll ends its job. Each batch's id is logged
  when it is created, so a batch left running can be found on the server.
- After Ctrl-C no batch is created: a job whose file is still uploading finishes the upload and stops there.
  The run stops waiting for batches already created after the next poll, and they keep running on the
  server.

### Model Server

Configures connection to the model serving backend:

```yaml
server:
  type: vllm                                          # Server type (vllm|sglang|tgi|ollama|mock); vLLM, SGLang and TGI verified
  model_name: "HuggingFaceTB/SmolLM2-135M-Instruct"   # Optional; auto-detected from /v1/models if unset
  base_url: "http://0.0.0.0:8000"                     # Required server endpoint
  ignore_eos: true                                    # Whether to ignore End-of-Sequence tokens
  api_key: ""                                         # Optional API key for authenticated endpoints
  cert_path: ""                                       # Optional path to a client TLS certificate (mutual TLS)
  key_path: ""                                        # Optional path to the private key for cert_path
  wait_for: ready                                     # What to wait for before the first request (ready|reachable|none)
  wait_timeout: 600                                   # Optional; seconds the wait_for wait may last (default 600)
```

`server.type` selects the model server (vLLM by default). Verified servers are vLLM,
SGLang, and TGI; the `mock` type runs against a built-in client that needs no network.
`ollama` serves the `completion`, `chat`, `ollama_generate` and `ollama_chat` API types and
exports no Prometheus metrics, so a config with `server.type: ollama` and `metrics.type: prometheus`
is rejected, as is `load.type: batch`. Ollama model names such as `smollm:135m` are not Hugging Face
ids, so set `tokenizer.pretrained_model_name_or_path`.

`server.model_name` is optional. When it is unset, the client queries
`GET {base_url}/v1/models` and uses the first entry's `id` as the model name, so
servers that serve exactly one model need no model identifier at all. The lookup:

- Reuses the connection settings of the benchmark: `api_key`, and `cert_path`/`key_path`
  when the endpoint requires mutual TLS.
- Uses `load.request_timeout` when set, falling back to a bounded 30-second probe so an
  unresponsive server fails startup instead of hanging it.
- When the tokenizer path is also unset, the tokenizer is loaded under the resolved
  model name, falling back to the entry's `root` (the real model path that vLLM reports
  when `--served-model-name` is a route alias). This fallback also applies when
  `server.model_name` is set explicitly: if that name cannot load a tokenizer, the
  client probes `/v1/models` and the entry whose `id` matches the configured name
  supplies `root`. A name that loads its own tokenizer triggers no probe, so pinning a
  real model path costs nothing. If neither loads, the error names
  `tokenizer.pretrained_model_name_or_path` so the setting can be pinned explicitly.
- The `root` fallback relies on vLLM reporting the model path there. SGLang reports the
  served name instead, so behind `--served-model-name` there is no path to fall back to
  and the tokenizer cannot be auto-detected: pin
  `tokenizer.pretrained_model_name_or_path` when serving an SGLang alias.

The same `/v1/models` lookup validates LoRA adapter names when
`load.lora_traffic_split` is configured.

`server.wait_for` sets what the client waits for before the first request. The wait
polls the profile's readiness route (`/health` for vLLM, `/v1/models` for SGLang,
TGI and Ollama) once a second for up to `server.wait_timeout` seconds, 600 by default:

- `ready` (default): until the route answers 200. A 404 means the route is not served
  there, and the run starts without waiting.
- `reachable`: until the route gives any HTTP response. A gateway in front of a pool
  that has scaled to zero answers 503, and the run's first requests are what bring the
  servers up. A probe that connects and then gets no response within 5 seconds also
  counts, since such a gateway may hold it until a backend exists.
- `none`: no wait.

With `ready`, a route that answers anything other than 200, 404, 401 or 403 is polled for
the whole budget, and the run then fails. Lower `server.wait_timeout` to fail sooner.

The `reachable` probe is itself a request to the gateway. A gateway that scales up on
any request starts the cold start at the probe rather than at the first measured
request, so the run measures only what is left of it. Use `none` when the whole cold
start has to land inside the run.

With `reachable` or `none`, the client sends nothing else to the server before the
run. `server.model_name` is required, the tokenizer loads from
`tokenizer.pretrained_model_name_or_path` or else `server.model_name` with no `root`
fallback, and LoRA adapter names are not checked.

```yaml
server:
  type: vllm
  base_url: http://gateway:80
  model_name: Qwen/Qwen3-8B
  wait_for: reachable
```

Example — let both the model name and the tokenizer be auto-detected:

```yaml
server:
  type: vllm
  base_url: "http://0.0.0.0:8000"
```

### Metrics Collection

Sets up performance metrics collection:

```yaml
metrics:
  type: prometheus|default        # Metrics backend type
  prometheus:                     # Required when type=prometheus
    url: "http://localhost:9090"  # Prometheus server URL
    scrape_interval: 15           # Metrics scrape interval (seconds)
    google_managed: false         # Whether using Google Managed Prometheus (see 'Google Managed Prometheus (GMP) Requirements' section)
    bearer_token: ""              # Optional bearer token for authenticated Prometheus servers
    verify_ssl: true              # Verify the server's TLS certificate (disable for self-signed certificates)
    headers: {}                   # Optional extra HTTP headers sent with every query
    filters: []                   # List of metric names to collect
```

#### Google Managed Prometheus (GMP) Requirements

When setting `google_managed: true`, `inference-perf` queries the GMP API directly. You must configure [Application Default Credentials (ADC)](https://cloud.google.com/docs/authentication/application-default-credentials) in your environment with sufficient permissions.

1. **Required Permissions**
   The identity used by ADC must have the Monitoring Viewer role:
   * `roles/monitoring.viewer`

2. **Environment Configuration**
   * **GKE Cluster:** Ensure the Pod is running with [Workload Identity](https://cloud.google.com/kubernetes-engine/docs/how-to/workload-identity) enabled and linked to a Google Service Account (GSA) with the required role.
   * **GCE VM:** Ensure the [VM's attached Service Account](https://cloud.google.com/compute/docs/access/service-accounts#associating_a_service_account_to_an_instance) has the required role.
   * **Local Development:** Authenticate using your user credentials:
     ```bash
     gcloud auth application-default login
     ```
     > **Note:** Your personal user account must have the `monitoring.viewer` role on the target GCP project.

**Common Error:**
Failing to configure these permissions will result in API errors similar to:
```text
ERROR - error executing query: 403 Client Error: Forbidden for url: [https://monitoring.googleapis.com/v1/projects/](https://monitoring.googleapis.com/v1/projects/)...
```

### Reporting

Controls benchmark report generation:

```yaml
report:
  request_lifecycle:
    summary: true             # Generate high-level summary
    per_stage: true           # Include breakdown by load stage
    per_request: false        # Enable detailed per-request logs (verbose)
    per_request_fields:       # Control fields included in per_request_lifecycle_metrics.json
      request: true           # Include raw request payloads
      response: true          # Include raw response payloads
      info: true              # Include structured request/response metadata
      response_chunks: true   # Include raw streaming chunks inside info.response_metrics
      computed_metrics: false # Include computed per-request latency metrics (TTFT/TPOT/ITL/...)
    per_adapter: false        # Generate metrics grouped by LoRA adapter
    per_adapter_stage: false  # Generate metrics grouped by adapter and stage
    percentiles: [0.1, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9] # List of percentiles to calculate
    use_server_output_tokens: false # Treat the server's usage.completion_tokens as the source of truth for output tokens.
    max_error_messages: 100   # Max number of unique error messages retained per error label (failures.by_label) and per bad tool call substitution entry
    use_server_output_tokens: false # Treat the server's usage.completion_tokens as the source of truth for output tokens.
  prometheus:
    summary: true             # Include Prometheus metrics summary
    per_stage: false          # Disable Prometheus stage breakdown
    raw_time_series: false    # Export the run's series as server_/runner_prometheus_time_series.json
    raw_time_series_interval: null # Range-query step in seconds; null uses metrics.prometheus.scrape_interval
    runtime_metric_filters: null # Non-empty list of PromQL matchers for the runner's target; null exports only server series
```

`raw_time_series` is off by default, so existing reports are unchanged and no
range queries are sent. Turning it on exports the model server's series, and the
runner's own series when `runtime_metric_filters` picks out its scrape target;
see [reports.md](reports.md#prometheus-time-series-export) for the artifacts,
the BR v0.2 fields they feed, and the classic-histogram scope. The interval and
filters stay valid while the export is off, so a CLI flag such as
`--report.prometheus.raw_time_series false` can turn it off for one run; a
warning says they have no effect.

For metrics-only per-request reports, disable the raw fields and enable
`computed_metrics` instead — this removes the multi-GB raw payloads while
keeping full per-request latency analysis:

```yaml
report:
  request_lifecycle:
    per_request: true
    per_request_fields:
      request: false
      response: false
      info: false
      response_chunks: false
      computed_metrics: true
```

Setting `info: false` removes the entire `info` block, including
`response_chunks`; in that case `response_chunks` has no effect.

Each entry includes `scheduled_time`, the request's scheduled timestamp, alongside
`start_time` and `end_time`. It also includes `stage_id` when set, so requests can
be grouped by load stage. These fields are included regardless of `per_request_fields`.

In `trace_session_replay` runs, each entry also carries a top-level
`session_id` naming the session the request belongs to, regardless of
`per_request_fields`. Other workloads do not set it.

`computed_metrics` (off by default) adds a `computed_metrics` block to each
successful entry with `request_latency`, `normalized_time_per_output_token`,
`time_to_first_token`, `time_per_output_token`, `inter_token_latency` (mean),
`inter_token_latencies` (per-token deltas), `input_tokens`, `output_tokens`,
`output_len`, `tpot_output_tokens`, and the request's
`ttft_slo_sec`/`tpot_slo_sec` SLOs (plus `request_latency_slo_sec` when a
request-latency/deadline SLO header is set) — the same values (and the same
tokenizer-based correction from raw streaming chunks) used to compute the
`summary_lifecycle_metrics.json` / `stage_*_lifecycle_metrics.json`
aggregates. Token counts keep the summary's provenance: `output_tokens` is the
server's `usage` count with the client count as the fallback, `output_len` is
the client-side re-tokenization, and `tpot_output_tokens` is the count N selected
by `use_server_output_tokens`. Measurable `time_per_output_token` divides by N - 1;
`normalized_time_per_output_token` divides by N. These three token counts are
integers, or `null` when response metrics are absent. Non-streamed or non-streamable
requests report `null` for `time_to_first_token`, `time_per_output_token`, and
`inter_token_latency`.

### Storage

Configures storage for benchmark results:

```yaml
storage:
  local_storage:
    path: "reports-{timestamp}"       # Local directory path
    report_file_prefix: null          # Optional filename prefix
  google_cloud_storage:               # Optional GCS configuration
    bucket_name: "your-bucket-name"   # Required GCS bucket
    path: "reports-{timestamp}"       # Optional path prefix
    report_file_prefix: null          # Optional filename prefix
  simple_storage_service:
    bucket_name: "your-bucket-name"   # Required S3 bucket
    path: "reports-{timestamp}"       # Optional path prefix
    report_file_prefix: null          # Optional filename prefix
    endpoint_url: null                # Optional custom endpoint (e.g. for S3-compatible stores)
    region_name: null                 # Optional AWS region name
    addressing_style: null            # Optional: "auto" (default), "virtual", or "path".
```

S3 report storage checks each key with `HeadObject` before uploading. It skips existing objects
and uploads when the check returns `404 Not Found`. For other errors, such as `403 Forbidden`,
it logs the failed check and skips that report without stopping the remaining uploads.

### Tokenizer

Optional tokenizer configuration for specialized tokenization:

```yaml
tokenizer:
  pretrained_model_name_or_path: "model-id"   # Optional; defaults to server.model_name, then that model's root
  trust_remote_code: true                     # Whether to trust custom tokenizer code
  token: ""                                   # HuggingFace access token for private models
  load_timeout: 300.0                         # Deadline in seconds for loading the tokenizer,
                                              # including any download from Hugging Face Hub.
                                              # Set to null to disable. Default: 300.
```

`tokenizer.pretrained_model_name_or_path` is optional. When it is unset, the tokenizer
is loaded under the resolved `server.model_name` -- configured or detected; if that name
is a server-side route alias the tokenizer has no files for, the client probes
`/v1/models` and falls back to the `root` of the matching entry (the real model path). When neither loads,
the error names this setting so it can be pinned explicitly. The path that resolved is
written back into the run config, so the report bundle's `config.yaml` shows it and
report generation counts tokens with the same tokenizer the run measured with -- note
that a resolved `root` is a path on the model server, so the bundled config describes
that server's environment rather than a portable one.

`load_timeout: null` can only be set in a YAML config file; the `--tokenizer.load_timeout` CLI flag parses a float and rejects `null`. The deadline applies to each tokenizer construction independently; a run constructs a tokenizer in several stages (data generation, the model server client, report generation), so the worst-case total wait is a small multiple of `load_timeout`.

### Credentials

A config can carry a credential in six places: `server.api_key`, `tokenizer.token`, an authentication header under `api.headers`, an authentication header under `load.traffic_classes[].headers`, `metrics.prometheus.bearer_token`, and an authentication header under `metrics.prometheus.headers`.

A run renders its config twice, to the log at startup and to `config.yaml` in the report bundle. Both copies replace these values with `[REDACTED]`, so pod logs and reports uploaded to GCS or S3 do not carry keys. The requests themselves still use the real values.

A header is masked when its name contains `auth`, `key`, `token`, `secret` or `cookie`, ignoring case. That covers `Authorization`, `x-api-key`, Kong's `apikey`, `X-Auth-Token` and Azure API Management's `Ocp-Apim-Subscription-Key`. Every other header is left as it is, so a rendered config still shows the routing setup the run used.

An empty value, such as `api_key: ""`, is not a credential and is left as it is.

Config validation errors name the setting that failed but do not quote its value, since the value can be a credential.

Because the saved `config.yaml` is redacted, re-running from it needs the credentials supplied again. Loading a config whose credentials still hold `[REDACTED]`, or the `**********` pydantic writes for a secret, fails with an error naming each setting. Supply the value in the file or with its flag, or remove the setting:

```bash
inference-perf --config_file reports-20260914-101500/config.yaml --server.api_key "$API_KEY"
```

### Observability

Runtime metrics inference-perf exports about the benchmark run itself (stage state, request counts, in-flight requests, latency histograms), as opposed to the server-side metrics it collects under [Metrics Collection](#metrics-collection). The metric set is documented in [runtime_metrics.md](./runtime_metrics.md).

```yaml
observability:
  metrics:
    port: 9464            # Port of the endpoint. 0 picks an ephemeral port, logged at startup
    linger_seconds: 30    # How long the endpoint stays up after the run ends. 0 stops it once the reports are saved
```

Metrics are always collected in-process, where they drive the progress bars. The HTTP `/metrics` endpoint starts only when `observability.metrics` is set, so a run that never asked for it opens no port. `metrics: {}` serves on the default port. A bare `metrics:` with nothing under it is YAML null and leaves the endpoint off. Passing `--observability.metrics.port` on the command line also turns it on.

The endpoint binds every interface, so a scraper reaches it by pod IP in Kubernetes or through `docker run -p`. The Helm chart values and the `deploy/` Job turn it on. The root `config.yml` does not, so the README quickstart exposes nothing. If the port cannot be bound, the run continues without the endpoint and logs an error. The reports are unaffected.

After the run ends the endpoint stays up for `linger_seconds` (default 30), counted from the end of the load, so a scraper can collect the final counters and the last stage's end timestamp. Report generation and saving happen inside that window, so the wait never delays the reports. Set `linger_seconds` to at least the scrape interval, or the last scrape may still miss the end of the run. The wait applies only when the endpoint is running, and `linger_seconds: 0` stops it as soon as the reports are saved. SIGINT or SIGTERM ends the wait immediately, and a run that was interrupted does not linger. The Helm chart and the `deploy/` Job inherit the 30 second default.

Transient signals (current stage, in-flight requests) only exist while the run is active, so they need a scraper attached during the run. The final numbers are in the reports.

## Full Configuration Examples

### Minimal Configuration

```yaml
data:
  type: shareGPT
load:
  type: constant
  stages:
  - rate: 1
    duration: 30
api: 
  type: chat
server:
  type: vllm
  model_name: HuggingFaceTB/SmolLM2-135M-Instruct
  base_url: http://0.0.0.0:8000
```

### Advanced Configuration

```yaml
load:
  type: constant
  stages:
  - rate: 1
    duration: 30
api: 
  type: completion
server:
  type: vllm
  model_name: HuggingFaceTB/SmolLM2-135M-Instruct
  base_url: http://0.0.0.0:8000
  ignore_eos: true
tokenizer:
  pretrained_model_name_or_path: HuggingFaceTB/SmolLM2-135M-Instruct
data:
  type: random
  use_chat_template: false  # wrap each prompt in the tokenizer's chat template (single user turn) before sending.
                            # Input lengths then target the fully templated prompt, so the server-side prefill
                            # token count still matches the configured length. Requires a tokenizer with a chat
                            # template, and every input length must exceed the template's fixed token overhead.
  input_distribution:
    min: 10             # min length of the synthetic prompts
    max: 100            # max length of the synthetic prompts
    mean: 50            # mean length of the synthetic prompts
    std_dev: 10         # standard deviation of the length of the synthetic prompts
    total_count: 100    # total number of prompts to generate to fit the above mentioned distribution constraints
  output_distribution:
    min: 10             # min length of the output to be generated
    max: 100            # max length of the output to be generated
    mean: 50            # mean length of the output to be generated
    std_dev: 10         # standard deviation of the length of the output to be generated
    total_count: 100    # total number of output lengths to generate to fit the above mentioned distribution constraints
metrics:
  type: prometheus
  prometheus:
    url: http://localhost:9090
    scrape_interval: 15
report:
  request_lifecycle:
    summary: true
    per_stage: true
    per_request: true
  prometheus:
    summary: true
    per_stage: true
```

### To Run Inference Perf Offline

```yaml
load:
  type: constant
  stages:
  - rate: 1
    duration: 30
api:
  type: chat
server:
  type: vllm
  model_name: ./models/SmolLM2-135M-Instruct
  base_url: http://0.0.0.0:8000
  ignore_eos: true
tokenizer:
  pretrained_model_name_or_path: ./models/SmolLM2-135M-Instruct
data:
  type: shareGPT
  path: ./data/shareGPT/ShareGPT_V3_unfiltered_cleaned_split.json # path to the downloaded shareGPT dataset (a .json file or a directory of .json files)
metrics:
  type: prometheus
  prometheus:
    url: http://localhost:9090
    scrape_interval: 15
report:
  request_lifecycle:
    summary: true
    per_stage: true
    per_request: false
  prometheus:
    summary: true
    per_stage: true
```

## Advanced Use Cases

### OpenTelemetry Trace Replay

Replay real-world LLM workloads captured as OpenTelemetry traces. This feature enables benchmarking with production traffic patterns, including complex dependency graphs, multi-turn conversations, and agent workflows.

#### Overview

OTel trace replay reconstructs the original call graph from trace files, preserving:
- **Sequential dependencies** — requests that must wait for predecessors
- **Parallel fan-outs** — concurrent requests with no dependencies
- **Shared-prefix patterns** — requests sharing common message history (KV-cache opportunities)
- **Output-aware replay** — substitutes recorded assistant messages with actual generated text for realistic growing-context behavior

#### How It Works

1. **Trace → Replay Graph**: Each trace file is converted to a directed acyclic graph (DAG) where:
   - LLM spans become nodes
   - Dependencies are inferred from message content (assistant messages matching predecessor outputs)
   - Timing gaps between calls are preserved as `wait_ms` delays

2. **Session-Based Execution**: Each trace file represents one *session*. The load generator controls:
   - How many sessions run concurrently (`concurrent_sessions`)
   - How many sessions to process per stage (`num_sessions`)
   - Optional rate limiting for session starts (`session_rate`)

3. **Output Substitution**: When a request depends on a predecessor's output, the recorded assistant message is replaced at runtime with the actual generated text, ensuring realistic KV-cache behavior for multi-turn conversations and agent chains.

#### Configuration

```yaml
data:
  type: otel_trace_replay
  otel_trace_replay:
    # Source — specify one:
    trace_files:                                  # List of specific trace files
      - "path/to/trace1.json"
      - "path/to/trace2.json"
    trace_directory: "path/to/traces/"            # OR: all .json files in directory
    # Either may be s3:// (e.g. "s3://bucket/runs/*/*-calls.jsonl.zst"); credentials come from AWS_* env vars or a profile
    remote_cache_dir: "/scratch/trace-cache"      # Cache for s3:// traces (default: <temp dir>/inference-perf-<user>/trace-cache)
    remote_cache_max_gb: 10                       # Cache disk budget; 0 keeps only running sessions' traces

    # Model configuration
    use_static_model: true                        # Override recorded model names
    static_model_name: "my-model"                 # Model to use for all requests
    model_mapping:                                # OR: remap per recorded name
      "gpt-4": "my-model"
      "gpt-3.5-turbo": "my-other-model"

    # Generation parameters
    default_max_tokens: 1000                      # Fallback if output tokens are set to 0 in the otel file
    replay_request_params: [reasoning_effort]      # Optional; defaults to [] (no recorded parameters replayed)

    # Error handling
    include_errors: false                         # Skip spans with error status, that is, status != 0 (default)
    skip_invalid_files: true                      # Skip unparseable trace files during replay

    # Replay output mitigation for malformed tool calls and truncated turns (off by default)
    bad_tool_call_handling: none                  # none|use_recorded — see docs/otel_trace_replay.md#bad-tool-call-handling
    truncated_output_handling: none               # none|use_recorded|fail — see docs/otel_trace_replay.md#truncated-turns

    # Output replay fidelity (default disabled)
    disable_output_substitution: false            # true = send recorded assistant outputs as-is (no live substitution); conflicts with inject_random_session_id / duplicate_sessions_target

load:
  type: trace_session_replay                      # Required for otel_trace_replay
  stages:
    - concurrent_sessions: 4                      # Max sessions active simultaneously
      num_sessions: 20                            # Run 20 sessions in this stage (omit when using duration)
      session_rate: 2.0                           # Optional: start max 2 sessions/sec
      duration: 1800                              # Optional: planned stop after 30 min; stage reports COMPLETED
      max_stage_duration: 2100                    # Optional: safety limit; reports FAILED. Must exceed duration
  num_workers: 4                                  # Worker processes
  worker_max_concurrency: 10                      # Max concurrent requests per worker
```

`replay_request_params: [reasoning_effort]` forwards recorded effort from native
OTel spans or Chat Completions, Responses, and Anthropic Messages wire captures.
Replay sends it as `reasoning_effort` for Chat Completions or
`output_config.effort` for Anthropic Messages. Spans do not record which API
produced them, so the value is passed through unchanged and checked against the
target API's documented values; a value the target does not accept is omitted,
with one warning per run. Model-specific support is still up to the target
server. With the default `[]`, replay sends neither field. Only
`otel_trace_replay` exposes this option, because the other replay sources have
no recorded effort to forward.

#### Stage Configuration

**`concurrent_sessions`** (required): Controls session-level concurrency
- `0` = unlimited (all sessions active at once, stress test mode)
- `N > 0` = at most N sessions active; when one completes, the next starts

**`num_sessions`** (optional): Number of sessions to run in this stage
- If omitted, runs all remaining sessions in the corpus
- Stages advance through the corpus sequentially (like standard load stages)

**`session_rate`** (optional): Rate limit for starting new sessions
- Omit for no rate limiting
- Useful for controlled ramp-up scenarios

**`duration`** (optional): Planned stage length in seconds — bound the stage by time rather than by session count
- At the deadline the stage stops dispatching and exits as COMPLETED
- Sessions still running are recorded as truncated: counted under `num_sessions_not_completed_active`, and left out of the session success/failure counts and duration percentiles. The requests they completed still count
- Each truncated session still reports its own split — `num_events_completed` plus `num_events_cancelled` adds up to `num_events`, with `success: null` — so being excluded from the aggregates does not mean being unaccounted for
- Whether the window is filled depends on the data generator. `otel_trace_replay` and `synthetic_agentic` replay their corpus once it is used up, each replay under its own session ID, so the corpus need not be sized by hand — and `duplicate_sessions_target` is rejected with `duration` for these two, since both would mint the same `_dupN` IDs. `weka_trace_replay` builds every session up front and so ends when its corpus does; raise its `duplicate_sessions_target` to cover the window. Either way a stage that falls short logs a warning saying by how much
- Wall-clock time is `duration` plus teardown, since in-flight requests are given a chance to finish

**`stop_condition`** (optional): End the stage on a condition rather than a fixed `duration`, e.g. `"(t >= 1800) | (errors >= 10)"`
- `duration: N` means `stop_condition: "t >= N"`, and everything above about `duration` applies to the time the condition holds by
- At most one of `num_sessions`, `duration` and `stop_condition`. See [Stop Conditions](#stop-conditions)

**`max_stage_duration`** (optional): Wall-clock safety limit
- If exceeded, in-flight sessions are cancelled and stage exits as FAILED
- Distinct from `duration`: this is the fault signal, `duration` is the planned stop. Must be longer than `duration`, or the time `stop_condition` holds by, when both are set

#### Trace File Format

Traces must be JSON files with a `spans` array. Each LLM span requires:

```json
{
  "span_id": "unique-id",
  "trace_id": "trace-id",
  "start_time": "2024-01-01T00:00:00Z",
  "end_time": "2024-01-01T00:00:01Z",
  "name": "chat gpt-4",
  "attributes": {
    "gen_ai.request.model": "gpt-4",
    "gen_ai.input.messages": "[{\"role\":\"user\",\"content\":\"hello\"}]",
    "gen_ai.output.text": "hi there",
    "gen_ai.usage.prompt_tokens": 10,
    "gen_ai.usage.completion_tokens": 5
  }
}
```

Token counts are read from `gen_ai.usage.prompt_tokens` / `gen_ai.usage.completion_tokens` (also accepts `input_tokens` / `output_tokens`). If absent, a 4 chars/token estimate is used.

#### Example Configurations

**Simple Sequential Replay:**
```yaml
data:
  type: otel_trace_replay
  otel_trace_replay:
    trace_files:
      - "examples/otel/test_traces/simple/simple_chain.json"
    use_static_model: true
    static_model_name: "HuggingFaceTB/SmolLM2-135M-Instruct"
    default_max_tokens: 100

load:
  type: trace_session_replay
  stages:
    - concurrent_sessions: 1  # One session at a time
  num_workers: 4
  worker_max_concurrency: 10

server:
  type: vllm
  base_url: "http://localhost:8000"
  model_name: "HuggingFaceTB/SmolLM2-135M-Instruct"
```

**Multi-Stage with Rate Limiting:**
```yaml
data:
  type: otel_trace_replay
  otel_trace_replay:
    trace_directory: "examples/otel/test_traces/advanced"
    use_static_model: true
    static_model_name: "my-model"

load:
  type: trace_session_replay
  stages:
    - concurrent_sessions: 2
      num_sessions: 10
      session_rate: 1.0      # Warm-up: 2 concurrent, 1/sec start rate
    - concurrent_sessions: 5
      num_sessions: 20
      session_rate: 2.0      # Ramp-up: 5 concurrent, 2/sec start rate
    - concurrent_sessions: 10
                             # Final stage: 10 concurrent, all remaining sessions
  num_workers: 8
  worker_max_concurrency: 20
```

#### Use Cases

- **Production Traffic Replay**: Benchmark with real user interaction patterns
- **Agent Workflow Testing**: Replay complex multi-step agent traces with tool calls
- **Multi-Turn Conversation Analysis**: Test KV-cache efficiency with realistic conversation flows
- **Dependency Graph Validation**: Verify server behavior under complex request dependencies
- **Comparative Analysis**: Replay the same traces against different model configurations

#### Architecture Notes

Unlike standard data generators that produce independent requests, OTel trace replay operates at the session granularity. Each session is a complete trace file with an internal dependency graph. The load generator:

1. Activates sessions according to `concurrent_sessions` limit
2. Dispatches all events for a session immediately (workers handle internal parallelism)
3. Each event blocks until its predecessors complete and outputs are available
4. Tracks session completion and starts new sessions as slots become available

This design preserves the causal structure of the original workload while allowing the load generator to control session-level concurrency and throughput.
