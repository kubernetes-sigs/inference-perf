# Architecture & Design

This document describes the high-level architecture of `inference-perf`, its core components, data and control flows, and the metrics collected during benchmark runs.

## System Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./images/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./images/architecture-light.svg">
  <img alt="inference-perf Architecture Diagram" src="./images/architecture-light.svg">
</picture>

## Core Components

### 1. CLI & Configuration (`inference_perf/config/`, `inference_perf/tools/convert/`)

All benchmark parameters are modeled with strict Pydantic v2 schemas (`Config`) and can be supplied via a YAML configuration file, overridden via dot-path CLI flags, or translated from peer tools (`vllm bench serve`, `aiperf profile`) using `inference-perf-convert`.

- Validates cross-section invariants at startup (e.g., load-type/stage compatibility, trace-replay requirements, multimodal and batch constraints, credential redaction).
- Compiles SymPy expressions for length/count distributions, time-varying rate schedules, and stage `stop_condition` predicates (see [expressions.md](./expressions.md)).
- Supports reproducible workloads via a configurable `load.base_seed`.

### 2. DataGen & Tokenizer (`inference_perf/datagen/`, `inference_perf/mediagen/`, `inference_perf/payloads/`)

Data generators produce prompt payloads or session DAGs aligned with the configured API type, input/output token distributions, and workload pattern:

- **Real-World Datasets**: ShareGPT, CNN/DailyMail, Infinity Instruct, Billsum Conversations, and VisionArena (image chat), with length filtering and streaming/lazy loading.
- **Synthetic & Structured Workloads**: Random token-length sampling (with optional chat templating), synthetic distributions/expressions, shared-prefix prompt groups (including multi-turn chat), and multimodal media synthesis (image, video, and audio payloads via `mediagen/` and `payloads/`).
- **Agentic & Trace Replay**: Session-oriented replay built on a shared `ReplayGraph` runtime (`ReplayGraphSessionGeneratorBase`) supporting OTel trace replay, Weka trace replay, TraceLab trace replay, and procedural `synthetic_agentic` workloads (with lazy graph construction, causal dependency tracking, live output substitution, and Local/HF Hub/S3/zstd trace stores), alongside `conversation_replay` for multi-turn concurrent conversations and Azure timestamped traces.
- **Tokenizer**: Resolves a HuggingFace tokenizer explicitly from config or infers it from the target model server so prompt sizing and client-side token timelines stay consistent.

### 3. LoadGen & Multi-Process Worker Pool (`inference_perf/loadgen/`, `inference_perf/circuit_breaker/`)

The load generator orchestrates multi-stage execution and scales to 10k+ QPS using a cgroup-aware multi-process worker pool (`forkserver` on POSIX, `spawn` on Windows) where each worker runs an `asyncio` (`uvloop`) event loop bounded by `worker_max_concurrency` and `worker_max_tcp_connections` (or a single in-process loop when `num_workers: 0`). See [loadgen.md](./loadgen.md) for the worker-pool architecture diagram.

- **Load Patterns**: `constant` (fixed or time-varying rate expressions), `poisson`, `concurrent`, `trace_replay`, `trace_session_replay` (session concurrency and causal DAG dispatch), and `batch` (OpenAI Batch API `/v1/files` + `/v1/batches`).
- **Stage Orchestration & Sweeps**: Sequential multi-stage runs, automatic linear/geometric saturation sweeps (`load.sweep`), and bounded stage teardown (`stage_teardown_grace_seconds`) that cleanly drains or cancels in-flight requests so reporting always runs.
- **Traffic Shaping & Adaptive Control**: Weighted per-request `traffic_classes` (correlated headers and metric labels), Multi-LoRA traffic splits (`lora_traffic_split`), expression-based `stop_condition` early termination, and declarative `circuit_breakers` (consecutive or rate-over-window triggers).

### 4. API Adapters & Model Server Clients (`inference_perf/apis/`, `inference_perf/client/modelserver/`, `inference_perf/client/batch/`)

Engine-agnostic request encoding and async HTTP (`aiohttp`) transport allow apples-to-apples comparisons across serving stacks:

- **API Adapters**: OpenAI Completions, Chat Completions, Embeddings, Rerank, Audio Transcription & Translation, and Batch API; Anthropic Messages; vLLM native `/inference/v1/generate` (token IDs) and `/pooling`; SGLang native `/generate`; Ollama native `/api/generate` and `/api/chat`; TGI native `/generate` and `/generate_stream` (experimental), and KServe v2 HTTP (`/v2/models/{model}/infer`, `/generate`, and `/generate_stream`).
- **Model Server Clients**: Dedicated clients for **vLLM**, **SGLang**, **TGI**, **Ollama**, **Triton**, and **Mock**, compatible with OpenAI-compliant serving stacks such as llm-d, Dynamo, and Kubernetes Gateway API Inference Extension.
- **Wire & Resilience Features**: Streaming SSE parsing (capturing text, reasoning channels, tool-call deltas, and optional `return_token_ids`), structured output (`response_format`), experimental async HTTP 202 enqueue/polling, per-request SLO and session-affinity headers, bearer auth, mTLS, readiness probes (`wait_for`), and pre-header connection retries.

### 5. Metrics Collection & Observability (`inference_perf/metrics/`, `inference_perf/observability/`, `inference_perf/client/server_metrics/`)

- **Client-Side Collectors**: `LocalRequestMetricCollector` (`num_workers: 0`) and `MultiprocessRequestMetricCollector` (`num_workers > 0`) gather `RequestLifecycleMetric` records alongside `SessionMetricsCollector` for session-replay runs. Registered observers receive live completions to drive circuit breakers, the stop-condition monitor, and runtime metrics.
- **Server-Side Metrics Client**: Queries Prometheus or Google Managed Prometheus (GMP) over PromQL for aggregate and per-stage engine metrics exposed by vLLM, SGLang, or TGI.
- **Runtime Observability**:
  - Optional self-telemetry HTTP `/metrics` endpoint (`observability.metrics`) with post-run linger and Kubernetes `PodMonitor` / GMP `PodMonitoring` manifests (see [runtime_metrics.md](./runtime_metrics.md)).
  - Optional OpenTelemetry (OTLP) distributed tracing following GenAI semantic conventions (per-request, per-session, or per-stage traces exported to Jaeger, Tempo, or any OTLP collector; see [otel_instrumentation.md](./otel_instrumentation.md)).
  - Live terminal progress bars and Rich summary tables.

### 6. Report Generation, Validation & Storage (`inference_perf/reportgen/`, `inference_perf/client/filestorage/`)

After load completes, `ReportGenerator` aggregates client metrics, session metrics, and server-side Prometheus queries into structured outputs:

- **Native Lifecycle Reports (JSON)**: Summary, per-stage, optional per-request (with configurable fields and computed metrics), per-adapter / per-adapter-stage, session lifecycle, batch lifecycle, goodput SLO compliance, Prometheus server summaries, and redacted `config.yaml` (see [reports.md](./reports.md)).
- **Standardized BR0.2 Partials (YAML)**: Always-emitted `llmd-benchmark-report` v0.2.1 per-stage partial files (`inference-perf.partial.stage_N.yaml`) designed for clean composition with infrastructure metadata (see [br_v0_2.md](./br_v0_2.md)).
- **Automated Validation**: Runs per-stage, summary, session, per-request, BR0.2, and cross-report sanity checks (e.g., token-count agreement, `ignore_eos` output shortfalls, cold/zero cache warnings) written to `validation.json`.
- **Storage Backends**: Saves reports to the local filesystem, Google Cloud Storage (GCS), or Amazon S3 / S3-compatible object storage.

### 7. Post-Run Analysis (`inference_perf/analysis/`)

Running `inference-perf --analyze <report-dirs...>` processes generated reports offline to produce:

- Single-run and multi-run comparison plots (Latency vs QPS, Throughput vs QPS, Goodput vs QPS, Throughput vs Latency) with configurable rate axes and latency statistics (see [analysis.md](./analysis.md)).
- Request label slicing via `--analyze-group-by-labels`, outputting per-slice summary tables and `label_slices.json`.

## Metrics Collected

See [metrics.md](./metrics.md) for exact formulas and token-accounting rules, and [runtime_metrics.md](./runtime_metrics.md) for exported self-telemetry.

### Client-Observed Metrics

- **Throughput**: Output tokens/sec, input tokens/sec, total tokens/sec, requests/sec, and per-modality media rates (images/sec, videos/sec, audio/sec).
- **Latency** (mean, min, max, median, and configurable percentiles such as p90, p95, p99, p99.9):
  - Time to First Token (**TTFT**) and Time to First Output Token (**TTFO**, excluding reasoning tokens)
  - Time per Output Token (**TPOT**) and Normalized TPOT (**NTPOT**)
  - Inter-Token Latency (**ITL**)
  - End-to-end request latency and load-generator schedule delay
- **Request & Token Accounting**: Prompt tokens (including cached/uncached breakdown when reported), client and server output token counts, mismatch counters, finish reasons, output shortfalls, failure breakdowns by error label, and teardown-cancelled request counts.
- **Session & Goodput Metrics**: Session completion/failure counts and cause codes, session duration, events/tokens per session, session KV cache hit rate, and SLO goodput rates/percentages.

### Server-Side Metrics (via Prometheus / GMP)

Collected when a Prometheus or GMP metrics client is configured (availability depends on the model server):

- **Serving State & Capacity**: Running requests, queue length, swapped requests, preemptions, and KV cache utilization.
- **Cache Efficiency**: Prefix cache hits/queries (internal and external), cached prompt tokens, multimodal cache hits/queries, and KV block lifetime/reuse stats.
- **Engine Timing & Throughput**: Server-reported prompt/output tokens, request latency, TTFT, TPOT, ITL, queue time, prefill time, decode time, and iteration token counts.
