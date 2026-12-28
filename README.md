[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![GitHub Release](https://img.shields.io/github/v/release/kubernetes-sigs/inference-perf.svg?label=Release)](https://github.com/kubernetes-sigs/inference-perf/releases/latest)
[![PyPI Release](https://img.shields.io/pypi/v/inference-perf.svg?label=PyPI%20Release)](https://pypi.python.org/pypi/inference-perf)
[![Container Image](https://img.shields.io/badge/Container-latest-blue)](https://quay.io/inference-perf/inference-perf)
[![Tests](https://img.shields.io/github/actions/workflow/status/kubernetes-sigs/inference-perf/unit_test.yml?branch=main&label=Tests)](https://github.com/kubernetes-sigs/inference-perf/actions/workflows/unit_test.yml)
[![Coverage Status](https://coveralls.io/repos/github/kubernetes-sigs/inference-perf/badge.svg?branch=main)](https://coveralls.io/github/kubernetes-sigs/inference-perf?branch=main)
[![Join Slack](https://img.shields.io/badge/Join_Slack-blue?logo=slack)](https://kubernetes.slack.com/?redir=%2Fmessages%2Finference-perf)
[![DOI](https://joss.theoj.org/papers/10.21105/joss.10314/status.svg)](https://doi.org/10.21105/joss.10314)

# Inference Perf

Inference Perf is a production-scale GenAI inference performance benchmarking tool that allows you to benchmark and analyze the performance of inference deployments. It is agnostic of model servers and can be used to measure performance and compare different systems apples-to-apples.

It was founded as a part of the inference benchmarking and metrics standardization effort in [wg-serving](https://github.com/kubernetes/community/tree/master/wg-serving) to standardize the [benchmark tooling](https://github.com/kubernetes-sigs/wg-serving/tree/main/proposals/013-inference-perf) and the [metrics](https://docs.google.com/document/d/1SpSp1E6moa4HSrJnS4x3NpLuj88sMXr2tbofKlzTZpk/edit?usp=sharing&resourcekey=0-ob5dR-AJxLQ5SvPlA4rdsg) used to measure inference performance across the Kubernetes and model server communities.

---

## 🏗️ Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/architecture-light.svg">
  <img alt="inference-perf Architecture Diagram" src="docs/images/architecture-light.svg">
</picture>

See [docs/design.md](./docs/design.md) for a detailed walkthrough of each component and data flow.

---

## 🌟 Key Capabilities

### 📊 Rich Metrics, Reports & Analysis
- **Comprehensive Latency & Token Metrics**: TTFT, TTFO (reasoning vs answer separation), TPOT, ITL, Normalized TPOT, finish reasons, output shortfalls, and optional server-provided token timelines (`return_token_ids`).
- **Throughput & Goodput**: Input, output, total token, and multimodal media throughput, plus SLO-based goodput (config-wide or per-request headers). See [metrics.md](./docs/metrics.md) and [goodput.md](./docs/goodput.md).
- **Standardized Reports & Validation**: Native JSON lifecycle, session, and batch reports, automated cross-report validation (`validation.json`), and always-emitted BR0.2 YAML partials ([br_v0_2.md](./docs/br_v0_2.md)), saved to Local FS, GCS, or S3.
- **Observability & Visualization**: Built-in Prometheus runtime `/metrics` exposition, OpenTelemetry (OTLP) GenAI tracing, multi-run comparison charts, and request label slicing (`--analyze-group-by-labels`). See [analysis.md](./docs/analysis.md).

### 🧠 Smart Data Generation
- **Real-world Datasets**: Support for ShareGPT, CNN DailyMail, Infinity Instruct, Billsum, and the VisionArena image dataset.
- **Synthetic & Random**: Configure exact input/output distributions or SymPy expressions, chat templates, and shared-prefix / multi-turn chat workloads.
- **Multimodal**: Synthetic image, video, and audio payloads with per-modality reporting. Resolutions/profiles/durations are passed through as-is; pick values within your model's accepted range. See [docs/config.md](docs/config.md#multimodal-data-generation).
- **Agentic & Trace Replay**: Replay causal DAG sessions with live output substitution from OTel, Weka, and TraceLab traces (Local, HF Hub, S3, zstd), procedural `synthetic_agentic` workflows, and multi-turn `conversation_replay`.

### ⏱️ Flexible Load Generation
- **Load Patterns**: Constant rate (including time-varying rate expressions), Poisson arrival, fixed concurrency, Azure trace replay, causal `trace_session_replay`, and OpenAI Batch API (`batch`).
- **Adaptive Control & Traffic Shaping**: Multi-stage runs, automatic saturation sweeps, expression-based `stop_condition` predicates, circuit breakers, weighted `traffic_classes`, and Multi-LoRA traffic splits.

### 🚀 High Scalability
- **10k+ QPS**: Scales via a cgroup-aware multi-process worker pool (`forkserver`/`spawn`) with per-worker `asyncio` + `uvloop` event loops and bounded stage teardown. See [loadgen.md](./docs/loadgen.md).
- **Automatic Saturation Detection**: Find the limits of your system via linear or geometric sweeps.

### 🔌 Engine & Protocol Agnostic
- Verified support for **vLLM**, **SGLang**, **TGI**, **Ollama**, and **Triton** (plus Mock), with Prometheus / Google Managed Prometheus server-side metrics for vLLM, SGLang, and TGI.
- Supports OpenAI Completion, Chat, Responses (stateless), Embeddings, Rerank, Audio Transcription/Translation, and Batch APIs, Anthropic Messages, vLLM native `/inference/v1/generate` (token IDs), SGLang native `/generate`, Ollama native `/api/generate` & `/api/chat`, TGI native `/generate` & `/generate_stream` (experimental), KServe v2 HTTP (`/v2/models/{model}/infer`, `/generate` & `/generate_stream`), structured outputs, async HTTP 202 polling, and any OpenAI-compatible serving stack (e.g., llm-d, Dynamo, Gateway API Inference Extension).

---

## 🚀 Quick Start

### Run Locally

1. Install `inference-perf`:
   ```bash
   pip install inference-perf
   ```

2. Run a benchmark with a simple random workload:
   ```bash
   inference-perf --server.type vllm --server.base_url http://localhost:8000 --data.type random --load.type constant --load.stages '[{"rate": 10, "duration": 60}]' --api.streaming true
   ```

Alternatively, you can run using a configuration file:
```bash
inference-perf --config_file config.yml
```

Coming from `vllm bench serve` or `aiperf profile`? `inference-perf-convert` turns a peer argument list
into a config and refuses wherever the mapping would change the workload; see
[Converting a run automatically](./docs/comparability.md#converting-a-run-automatically).

### Sample Output
When you run `inference-perf`, it displays a rich summary table in the CLI:

![Metrics Summary](./docs/images/metrics-summary.png)

### Run in Docker
```bash
docker run -it --rm -v $(pwd)/config.yml:/workspace/config.yml quay.io/inference-perf/inference-perf
```

### Run in Kubernetes
Refer to the [guide](./deploy/README.md) in `/deploy`.

---

## 📚 Documentation Hub

Explore detailed documentation for specific topics:

| Topic | Description | Link |
| :--- | :--- | :--- |
| **Architecture & Design** | High-level component architecture, data flow, and collected metrics. | [design.md](./docs/design.md) |
| **Configuration** | Full YAML configuration schema and options. | [config.md](./docs/config.md) |
| **CLI Flags** | All command line flags: global options and configuration overrides. | [cli_flags.md](./docs/cli_flags.md) |
| **Expressions** | Mathematical expressions for distributions, rate schedules, and stop conditions. | [expressions.md](./docs/expressions.md) |
| **Load Generation** | Detailed explanation of load patterns and multi-worker setup. | [loadgen.md](./docs/loadgen.md) |
| **Collected Metrics** | Definitions of TTFT, TPOT, ITL, etc. | [metrics.md](./docs/metrics.md) |
| **Emitted Metrics** | Prometheus metrics inference-perf exports about its own runtime. | [runtime_metrics.md](./docs/runtime_metrics.md) |
| **Comparability** | Configuring runs that are comparable with other benchmarking tools. | [comparability.md](./docs/comparability.md) |
| **Goodput** | How to measure requests meeting SLOs. | [goodput.md](./docs/goodput.md) |
| **Reports** | Understanding generated JSON reports. | [reports.md](./docs/reports.md) |
| **OTel Observability** | Instrument benchmark runs with OpenTelemetry tracing to export to Jaeger, Tempo, etc. | [otel_instrumentation.md](./docs/otel_instrumentation.md) |
| **OTel Trace Replay** | Data/load type for replaying production traces with complex dependency graphs. | [otel_trace_replay.md](./docs/otel_trace_replay.md) |
| **Synthetic Agentic** | Data/load type for generating agentic workloads (tool loops, sub-agent fan-out, context growth) procedurally, without a recorded trace. | [synthetic_agentic.md](./docs/synthetic_agentic.md) |
| **Weka Trace Replay** | Data/load type for replaying raw Weka agent traces via graph-based session execution. | [weka_trace_replay.md](./docs/weka_trace_replay.md) |
| **TraceLab Trace Replay** | Data/load type for replaying TraceLab agentic traces via graph-based session execution. | [tracelab_trace_replay.md](./docs/tracelab_trace_replay.md) |
| **Conversation Replay** | Data/load type for benchmarking concurrent multi-turn agentic conversations with configurable distributions. | [conversation_replay.md](./docs/conversation_replay.md) |
| **BR0.2 Reports** | Always-emitted llm-d-benchmark BR0.2 partial per stage; designed for clean yq-merge with other producers. | [br_v0_2.md](./docs/br_v0_2.md) |
| **Analysis** | Visualizations and plots for performance metrics. | [analysis.md](./docs/analysis.md) |
| **Troubleshooting** | Diagnosing anomalous results: measurement bugs vs workload mistakes vs real system behavior. | [troubleshooting.md](./docs/troubleshooting.md) |
| **E2E Tests** | Contributor guide to the end-to-end test tier: running and extending it. | [e2e_tests.md](./docs/e2e_tests.md) |
| **Mutation Testing** | Contributor guide to the advisory mutation ratchet: what it checks and what each failure means. | [mutation_testing.md](./docs/mutation_testing.md) |
| **Versioning & Stability** | Release cadence, SemVer rules, and 1.x stability contract. | [versioning.md](./docs/versioning.md) |
| **Supported versions** | Python, Kubernetes, and container image platforms covered for 1.x. | [versioning.md](./docs/versioning.md#supported-versions) |

---

## 🤝 Contributing & Community

We welcome contributions! Please join us:

- **Slack**: [#inference-perf](https://kubernetes.slack.com/?redir=%2Fmessages%2Finference-perf) channel in [Kubernetes workspace](https://slack.k8s.io/).
- **Community Meeting**: Weekly on Thursdays alternating between 09:00 and 11:30 PDT.
- **Code of Conduct**: Governed by the [Kubernetes Code of Conduct](code-of-conduct.md).

See [CONTRIBUTING.md](CONTRIBUTING.md) for details on how to get started.
