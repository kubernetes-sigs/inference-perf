# Enhancement Proposal: Emerging Agentic, Multimodal, and Task-Completion Workloads

| Field | Value |
| :--- | :--- |
| **Status** | Provisional |
| **Target Repository** | `kubernetes-sigs/inference-perf` |
| **Tracking Issue** | [#1257](https://github.com/kubernetes-sigs/inference-perf/issues/1257) |
| **Affected Packages** | `inference_perf/datagen/replay/`, `inference_perf/datagen/synthetic_agentic/`, `inference_perf/apis/`, `inference_perf/config/`, `inference_perf/utils/`, `inference_perf/reportgen/br/v0_2/`, `workload-catalog/` |
| **Compatibility** | 100% backwards-compatible with existing configurations, CLI flags, and report schemas |

---

## Table of Contents

1. [Summary](#1-summary)
2. [Motivation](#2-motivation)
   - [Goals](#21-goals)
   - [Non-Goals](#22-non-goals)
3. [Architectural Overview](#3-architectural-overview)
4. [Detailed Design](#4-detailed-design)
   - [4.1 ReplayGraph Runtime Hardening](#41-replaygraph-runtime-hardening)
   - [4.2 Universal Agent Trajectory Replay (`data.type: agent_trajectory_replay`)](#42-universal-agent-trajectory-replay-datatype-agent_trajectory_replay)
   - [4.3 Synthetic Agentic Extensions (`data.type: synthetic_agentic`)](#43-synthetic-agentic-extensions-datatype-synthetic_agentic)
   - [4.4 Concurrency, Arrivals, Routing, & Time-Horizon Calibration](#44-concurrency-arrivals-routing--time-horizon-calibration)
   - [4.5 Operational Semantics, Warmup, & Reproducibility](#45-operational-semantics-warmup--reproducibility)
5. [Workload Catalog Specification (7 Domains)](#5-workload-catalog-specification-7-domains)
6. [Testing, Validation, & Comparability Strategy](#6-testing-validation--comparability-strategy)
7. [Phased Rollout Plan](#7-phased-rollout-plan)
8. [Alternatives Considered](#8-alternatives-considered)
9. [Provenance & Attribution](#9-provenance--attribution)

---

## 1. Summary

This proposal extends `inference-perf` to accurately benchmark serving stacks across **seven emerging agentic, multimodal, and task-completion workload domains**: Agentic Coding, Enterprise Knowledge Work, Science & Math, Defensive Cybersecurity Assessment, Multimodal GUI/Browser Agents, Machine Learning Engineering & AI R&D, and Cross-OS & Mobile GUI Agents.

Rather than adding dozens of single-purpose data generators, this proposal reuses `inference-perf`'s existing `ReplayGraphSessionGeneratorBase`, `LoadType.TRACE_SESSION_REPLAY`, `mediagen`, and `synthetic_agentic` infrastructure and introduces:

1. **Targeted `ReplayGraph` runtime hardening**: runtime sliding-window image retention that preserves live substituted assistant turns, deterministic parity `ignore_eos` preservation on tool-advertising turns, opt-in branch-isolated failure handling for multi-root parallel rollouts, and uncapped token counting for long-context compaction checks.
2. **Two minimal, general-purpose core capabilities**:
   - A modular, lazy **`agent_trajectory_replay`** generator compiling canonical Harbor ATIF v1.x, OpenAI/ShareGPT message trajectories, and multimodal GUI step trajectories into `ReplayGraph`s.
   - Backwards-compatible **`synthetic_agentic`** extensions: asymmetric `tool_result_tokens`, mid-loop `context_compaction`, cross-session `system_head_scope`, sub-agent `::sa:` routing suffixes, multimodal screenshot attachment (`image_probability`, per-session resolution pinning, ViT-patch visual token accounting), and parallel `attempts_per_session` rollouts.
3. **Seven standardized `workload-catalog/` suites** with empirically calibrated YAML profiles, domain JSON themes, simulation-derived `config.json` metadata, and offline realized-shape regression tests.

---

## 2. Motivation

Today, LLM serving benchmarks in `inference-perf` primarily cover either single-turn synthetic distributions (`random`, `shared_prefix`, `synthetic`), classic chat/summarization datasets (`sharegpt`, `cnn_dailymail`), or text-only coding-agent trace replays (`weka_trace_replay`, `tracelab_trace_replay`, `otel_trace_replay`).

Modern agentic inference workloads stress fundamentally different subsystems of serving engines (vLLM, SGLang, TGI) and distributed routing/disaggregation stacks (Kubernetes Gateway API Inference Extension, `llm-d`, Dynamo):

- **Cross-session & multi-tenant prefix-tree routing**: enterprise automation with 32–48 shared tool schemas, heterogeneous OS/mobile fleet system heads, and multi-attempt ($\text{pass}^k$, Best-of-N, GRPO) shared-prefix bursts at $t=0$.
- **Long-horizon sawtooth KV-cache lifecycles**: deep single-turn and multi-turn tool loops (12–40+ steps) where 80–95% of prompt growth comes from tool observations (test logs, disassembly, telemetry, DOM trees, training stdout) punctuated by periodic context compaction resets.
- **Vision-encoder prefill & multimodal KV eviction cliffs**: desktop, browser, and mobile GUI agents where sliding-window screenshot retention invalidates KV prefixes on every step past window $W$, contrasting sharply with append-only + periodic compaction policies.
- **Asymmetric prefill vs. decode pressure (P/D disaggregation)**: extreme prefill-dominant RCA/GUI workloads (>150:1 prefill:decode) alongside decode-heavy mathematical proof, backend code synthesis, and GPU kernel authoring workloads (4k–16k output tokens).
- **Multi-tenant KV survival across long external tool waits**: EDA simulations, GPU training steps, and Xcode builds creating 10–60 s idle gaps between turns under concurrent KV memory pressure.

### 2.1 Goals

- Maximize reuse of `inference-perf`'s existing `ReplayGraph` runtime, `TRACE_SESSION_REPLAY` scheduler, `mediagen` synthesis, and `synthetic_agentic` framework.
- Keep all core capabilities and catalog workloads **100% engine-agnostic** across OpenAI-compatible serving stacks (vLLM, SGLang, TGI, Gateway API Inference Extension / `llm-d`).
- Support **both** verbatim real-dataset replay (`agent_trajectory_replay`) and zero-download procedural parameter sweeps (`synthetic_agentic`) across all seven domains.
- Guarantee every catalog profile is **empirically verified** against real built graphs: bounded peak prompt lengths matching native model context windows, verified compaction firing, minimal event-cap censoring (`<10%`), steady-state stage horizons, and realized (not hand-estimated) `config.json` statistics.

### 2.2 Non-Goals

- Building live sandboxed execution environments, Docker/VM/emulator runners, or quality evaluation graders.
- Adding per-benchmark bespoke data generators or hardcoding serving-engine assumptions.
- Modifying the existing `reportgen` JSON report schema in this proposal (session-level straggler tail, per-`request_session_id` slicing, succeeded-only SPS, and wait-vs-inference latency decomposition are tracked as a dedicated follow-up proposal to align schema changes separately).

---

## 3. Architectural Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./images/architecture-overview-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./images/architecture-overview-light.svg">
  <img alt="Emerging Workloads Benchmark Architecture" src="./images/architecture-overview-light.svg">
</picture>

### Why Two General-Purpose Capabilities Instead of Per-Benchmark Generators?

1. **Real-Dataset Replay (`data.type: agent_trajectory_replay`)**: Virtually all public agent evaluation suites serialize trajectories in one of three structural schemas:
   - **Harbor ATIF v1.x (`trajectory.json`)**: autonomous terminal, science, RCA, cybersecurity, and MLE runners carrying `agent.model_name`, `tool_definitions`, `steps[]` with inline `step.observation.results[{source_call_id, content, subagent_trajectory_ref}]`, external sub-agent trajectory references, timestamps, and multimodal content parts.
   - **OpenAI Chat / ShareGPT Message Trajectories (JSON/JSONL/HF)**: SWE-bench / `SWE-bench/SWE-smith-trajectories` (`split: tool`), `mini-swe-agent`, `tau-bench`, `Cybench`, `SEC-bench`, `CWE-Bench`, `AutoBaxBench`, `Gray Swan IPI`, and OpenHands/Inspect MLE logs.
   - **Multimodal Step-Trajectories (JSON/JSONL/HF)**: `OSWorld` (`xlangai/ubuntu_osworld_verified_trajs`), `AndroidWorld`, `VisualWebArena`/`WebArena`, and visual knowledge agents carrying per-step screenshots (file paths, base64, URLs, or HF `PIL.Image`/`bytes`), accessibility/DOM trees, agent thoughts, actions, and step execution latencies.
2. **Procedural Zero-Download Modeling (`data.type: synthetic_agentic`)**: Many frontier benchmarks are gated, require heavy container/emulator clusters to collect traces, or need controlled single-axis sweeps (concurrency, sliding-window size $W$, rollout factor $K$, prefix-sharing scope). Extending `synthetic_agentic` with a small set of orthogonal, opt-in knobs covers all seven domains without redundant code paths.

---

## 4. Detailed Design

### 4.1 ReplayGraph Runtime Hardening

Before introducing the new core capabilities, four targeted runtime improvements harden `ReplayGraphSessionGeneratorBase` and `CustomTokenizer` for multimodal, multi-attempt, and controlled parity workloads:

1. **Runtime Sliding-Window Image Retention (`GraphCall.max_retained_images`)**:
   - *Problem*: Pruning older screenshots at graph-compile time and truncating the `shared` segment forces intermediate turns into `unique` segments read from compile-time placeholder transcripts — overwriting live substituted assistant replies with placeholder text in default live mode (`disable_output_substitution: false`).
   - *Design*: Keep compile-time `ReplayGraph` segments strictly append-only (`shared` + `output` + `unique`). Carry `max_retained_images: Optional[int]` on `GraphCall` and apply `apply_image_retention` at runtime inside `SessionChatCompletionAPIData.wait_for_predecessors_and_substitute()` right before dispatch (both after `_build_messages_with_substitution()` and when substitution is disabled). Replacing the oldest excess image parts in-place with a short text placeholder preserves exact message counts (so downstream `shared` slicing remains aligned), keeps every prior live assistant turn intact, is idempotent across `EventOutputRegistry` snapshots, and mutates the wire prefix at the exact pruned image slot to faithfully reproduce server-side KV-cache prefix invalidation.
2. **Controlled Parity Mode `ignore_eos` Preservation**:
   - *Problem*: `SessionChatCompletionAPIData.to_request_body()` unconditionally forced `payload["ignore_eos"] = False` and injected `tool_choice` whenever `tool_definitions` was truthy — breaking exact decode-length parity even when `disable_output_substitution: true`.
   - *Design*: When `disable_output_substitution` is `True`, live outputs are never substituted into downstream turns, so EOS spill cannot corrupt subsequent tool calls. Gate both the `ignore_eos = False` override and forced `tool_choice` injection on `not self.disable_output_substitution`, preserving exact configured `ignore_eos` and avoiding grammar-engine (`xgrammar`/`outlines`) conflicts during controlled A/B parity runs.
3. **Opt-In Branch-Isolated Failure Scoping (`ReplayGraph.isolate_branch_failures`)**:
   - *Problem*: Parallel rollout sessions (`attempts_per_session = K`) share one scheduler `session_id` with $K$ independent root DAGs. Under default session-wide failure handling, one transient error in attempt 0 cancels all $K-1$ independent sibling attempts and immediately emits a session completion record, releasing the `concurrent_sessions` slot while sibling requests remain in flight and causing concurrency overshoot.
   - *Design*: Add `isolate_branch_failures: bool = False` on `ReplayGraph` (default `False`, keeping existing single-root and OTel multi-root behavior unchanged). When `True`, `skip_if_session_failed()` is bypassed so only causal DAG descendants fail via `EventFailedError`, independent sibling roots complete normally, and a single session completion record is emitted only once every event in the session drains.
4. **Uncapped Token Counting (`CustomTokenizer.count_tokens_unbounded`)**:
   - *Problem*: `CustomTokenizer.count_tokens()` caps counts at `tokenizer.model_max_length` (e.g., 32,768 on tokenizers shipped with 32k defaults), which silently prevents compaction triggers $\ge 48\text{k}$ from ever firing during graph construction.
   - *Design*: Add a separate thread-safe method `count_tokens_unbounded(text, add_special_tokens=True)` that avoids modifying the shared Rust tokenizer backend and returns the uncapped token count without altering `count_tokens`'s signature across subclasses.

---

### 4.2 Universal Agent Trajectory Replay (`data.type: agent_trajectory_replay`)

Implemented as a clean, modular subpackage (`inference_perf/datagen/replay/agent_trajectory/` containing `common.py`, `atif_adapter.py`, `openai_adapter.py`, `gui_adapter.py`, `generator.py`) built directly on `ReplayGraphSessionGeneratorBase` and registered in BR0.2 scenario metadata as `LoadSource.SAMPLED`:

| Capability | Design Details |
| :--- | :--- |
| **Input Sources & Lazy Loading** | Local files (`trace_files`), recursive directories (`trace_directory` supporting `.json`, `.jsonl`, `.json.gz`, `.jsonl.gz`), and streaming HuggingFace datasets (`hf_dataset_path` as string or dict kwargs). Uses `initialize_sessions_lazy` with O(1) `.jsonl` byte-offset indexing and `_build_session` so duration-bounded stages support corpus cycling and worker pickle payloads remain small. Raises actionable errors when a requested HF split does not exist. |
| **Harbor ATIF v1.x Adapter** | Reads `agent.model_name` (and `agent.model`), `tool_definitions`, and `steps[]` with `source: "agent"` (and `role` alias). Converts inline `step.observation.results[{source_call_id, content, subagent_trajectory_ref}]` into `role: "tool"` messages and recursively loads external `subagent_trajectory_ref.trajectory_path` files relative to `base_dir`, wiring sub-agent subgraphs with `::sa:{turn}_{idx}` suffixes and join predecessors. Retains compatibility aliases for separate `role: "observation"` steps and inline `subagent_trajectories`. |
| **OpenAI / ShareGPT Adapter** | Supports OpenAI `messages` (including JSON-encoded message lists and custom `messages_field`) and ShareGPT `conversations` (`human`/`gpt`/`function_call`/`observation`). Keeps `timestamps` index-aligned when top-level `system` is prepended. |
| **Multimodal GUI Adapter & Image I/O** | Compiles step lists with `screenshot_path`, `image_base64`, `image_url`, HuggingFace `PIL.Image` / `{"bytes": ...}` dicts, `accessibility_tree`/`dom`, `agent_thought`, `action`, and `execution_time_ms`. Applies step $t$'s `execution_time_ms` as the environment wait *before* step $t+1$ (step 0 always has `wait_ms = 0`). Optional `synthesize_missing_images: true` generates deterministic seeded PNGs via `mediagen.synthesis` when trajectory files omit raw pixels. |
| **Wait-Time Anchoring** | Anchors `wait_ms` to intervening non-agent (`observation`/`user`/`tool`) timestamps or subtracts recorded model `latency_ms`/`duration_ms`/`end_timestamp` (and anchors sub-agent joins to the latest sub-agent end timestamp) so recorded LLM and sub-agent execution latency is not double-counted on top of live inference latency. |
| **Tool-Image Compatibility** | `tool_image_attachment: user_followup \| tool` (default `user_followup`): on `APIType.Chat`, moves image parts inside ATIF tool observations into an immediately following `role: "user"` message so strict OpenAI/vLLM/SGLang Jinja templates do not return HTTP 400 on `image_url` inside `role: "tool"`. |
| **Token Accounting & Sanitization** | Uses `CumulativeTokenCounter` (`O(1)` per message via `count_tokens_unbounded`) for consistent input token accounting across all adapters. Sanitizes `:` and trailing `_dup\d+` patterns in raw `session_id`s so `event_id.split(":")[0]` and duplicate-session tracking never collide. |
| **Filtering & Parallel Attempts** | Evaluates `filter` *before* `attempts_per_session` expansion so `num_turns` and `total_tokens` reflect base trajectories. When `attempts_per_session > 1`, sets `graph.isolate_branch_failures = True` and rejects `disable_output_substitution: true` (since byte-identical non-root recorded turns would fabricate 100% cross-attempt prefix hits instead of diverging after turn 0). |

```yaml
data:
  type: agent_trajectory_replay
  agent_trajectory_replay:
    format: auto # auto | atif | openai_messages | multimodal_gui
    hf_dataset_path:
      path: SWE-bench/SWE-smith-trajectories
      split: tool
    num_dataset_entries: 256
    image_retention_window: 3
    tool_image_attachment: user_followup
    attempts_per_session: 1
    max_wait_ms: 15000
    use_static_model: true
    static_model_name: Qwen/Qwen3-Coder-30B-A3B-Instruct
load:
  type: trace_session_replay
  worker_max_concurrency: 512
  stages:
    - concurrent_sessions: 8
      num_sessions: 40
```

---

### 4.3 Synthetic Agentic Extensions (`data.type: synthetic_agentic`)

All new fields on `SyntheticAgenticConfig` are optional with backwards-compatible defaults, preserving 100% byte-identical behavior for existing configurations:

| Config Field | Type & Default | Purpose & Mechanics |
| :--- | :--- | :--- |
| **`tool_result_tokens`** | `Optional[Union[Distribution, str]] = None` | Sizes `role: "tool"` observation payloads from any distribution or SymPy expression using domain filler, modeling the 80–95% of prompt KV growth driven by file reads, test logs, telemetry, disassembly, and training output. Wired into `validate_max_model_len`. |
| **Mid-loop `context_compaction`** | Reuses existing `context_compaction` | Checks `_accumulated_wire_tokens()` (using `count_tokens_unbounded` + live visual tokens + tool catalog) **both** at turn boundaries and before each follow-up step inside a tool loop. When crossed mid-loop, emits a compacted continuation prompt `[system_head, user(summary + continuation)]` with `input_segments=[]` while preserving causal predecessors and `wait_ms`. Bounds peak prompt to `trigger + 1 step` and enables single-turn autonomous agents to exhibit authentic sawtooth KV lifecycles. |
| **`system_head_scope`** | `session \| theme \| global` (`session`) | Controls deterministic seeding of the system-prompt head and tool catalog. `session` preserves per-session uniqueness; `theme` produces a byte-identical system head and tool catalog across all sessions sharing a theme (enabling true cross-session prefix-tree caching and router affinity testing); `global` shares one system head across all themes. |
| **Sub-agent `::sa:` suffixes** | Automatic on fan-out children | Composes `::sa:d{depth}:sub{c}` onto `session_id_suffix` (composing cleanly with `::attempt:{a}`), matching ATIF and Weka trace replay routing granularity. |
| **`multimodal`** | `Optional[SyntheticAgenticMultimodalConfig] = None` | Attaches deterministic PNG/JPEG screenshots via `ImageDatagenConfig` + `mediagen.synthesis` with: `attachment` (`user_followup` default \| `tool` \| `user`), `max_retained_images` (enforced at runtime via `GraphCall.max_retained_images`), `image_probability` (`(0, 1]`, default `1.0` — lower values model occasional plot/figure inspection without invalidating prefixes on every CLI step), `pin_resolution_per_session` (default `True` so a session stays on one device resolution), `include_subagents` (default `False`), and `tokens_per_image_patch_pixels` (default `784` = $28\times 28$ ViT merge patches, wired into compaction checks and `validate_max_model_len`). |
| **`attempts_per_session`** | `int = 1` ($\ge 1$) | Compiles $K$ parallel root trajectories inside one `ReplayGraph` (`isolate_branch_failures=True`) sharing a byte-identical round-0 system head and task prompt, then diverging into $K$ independent seeded tool loops with distinct `::attempt:{0..K-1}` suffixes. |

> [!NOTE]
> **Synthetic Image Wire-Byte Caveat**: `mediagen.synthesis` generates solid-color PNG/JPEG images carrying authentic IHDR/SOF dimensions and portrait/landscape aspect ratios, which accurately exercise server-side VLM patch tiling and visual token budgets. However, solid-color images compress 5–60× smaller than real screenshots (and PNG can be slightly smaller than JPEG). When benchmarking HTTP ingress bandwidth, base64 encoding overhead, or CPU image decoding, use `agent_trajectory_replay` with real captured screenshots (e.g., OSWorld / AndroidWorld replay profiles).

---

### 4.4 Concurrency, Arrivals, Routing, & Time-Horizon Calibration

1. **Ramp-Limited Closed-Loop vs. True Open-Loop Arrivals**:
   - In `LoadType.TRACE_SESSION_REPLAY`, combining `concurrent_sessions: C` with `session_rate: R` behaves as **ramp-limited closed-loop** whenever $R \times \mathbb{E}[T_{\text{session}}] > C$: `session_rate` paces the initial $C/R$ second startup ramp (avoiding thundering-herd lockstep cold bursts), after which new sessions enter as active sessions finish.
   - True open-loop session arrivals require $C \ge 1.5\text{-}2 \times R \times \mathbb{E}[T_{\text{session}}]$ (and `worker_max_concurrency: 0` when uncapped in-flight dispatch is desired). Every catalog profile explicitly documents which regime it operates in.
2. **Steady-State Stage Sizing**:
   - Count-bounded stages target `num_sessions >= 4–5 × concurrent_sessions` (with `max_stage_duration` safeguards on long-horizon workloads) to prevent cold-cohort decay from dominating summary metrics.
   - Duration-bounded stages target `duration >= 2.5–3 × p90(session_duration)` so long sessions complete cleanly rather than being dropped as truncated.
3. **Router Session Affinity (`session_token_header_key` vs. `session_id_header_key`)**:
   - `api.session_token_header_key: x-session-token` echoes an opaque **server-assigned** response token stored locally per `request_session_id` (`<sid>::attempt:<a>` / `<sid>::sa:...`); nothing is sent on turn 0 until the server issues a token.
   - For routers expecting a client-generated affinity key from turn 0 onward (including `t=0` prefix bursts), configure `api.session_id_header_key` (e.g., `x-session-id`), which transmits `request_session_id` directly on every request.
4. **Time-Horizon Compression & KV-Pressure Calibration**:
   - Multi-hour quality evals (5–10 hour wall-clock horizons) are faithfully represented in **token and turn space** (full context accumulation, sawtooth compaction, high step counts) while bounding single external idle waits (`max_wait_ms` / `tool_call_latency_sec`) to **10–60 s** so benchmark stages complete in 15–45 minutes.
   - Because modern serving KV caches (vLLM APC, SGLang RadixAttention, LMCache) evict primarily under **memory pressure** rather than idle wall time alone, benchmarks testing KV offloading/eviction should size `concurrent_sessions` so total live KV across concurrent sessions reaches **1.5–3× replica HBM KV capacity**, scale any external cache TTL proportionally to the compression factor, and track server-reported `cached_tokens` hit ratio as the comparability metric.

---

### 4.5 Operational Semantics, Warmup, & Reproducibility

1. **Two-Level Arrival Model**:
   - **Session arrivals** are configured explicitly in `load.stages` (`concurrent_sessions` and optional constant-spacing `session_rate` at interval `1.0 / session_rate`), rather than replaying original trace wall-clock timestamps.
   - **Intra-session turn arrivals** are driven by causal DAG completion plus `wait_ms` (anchored to trace timestamps / `step_latencies_ms` / GUI `execution_time_ms` in `agent_trajectory_replay`, or sampled from `tool_call_latency_sec` / `user_think_time_sec` in `synthetic_agentic`), releasing worker concurrency permits while waiting.
2. **Stage Duration Bounds & Corpus Exhaustion / Cycling**:
   - **Count-bounded stages (`num_sessions`)** run until `min(num_sessions, available_sessions)` complete (with an optional hard wall-clock ceiling via `max_stage_duration`) and do **not** cycle automatically. If `concurrent_sessions > available_sessions`, active concurrency caps at `available_sessions`; later stages past corpus end are skipped with a warning unless supply is expanded (`duplicate_sessions_target` or larger `num_sessions`).
   - **Duration-bounded stages (`duration` / `stop_condition`)** automatically cycle via `initialize_sessions_lazy` for both `agent_trajectory_replay` and `synthetic_agentic`, keeping `concurrent_sessions` full even when `concurrent_sessions > corpus_size`. At the deadline, admission stops, in-flight requests drain within `load.stage_teardown_grace_seconds`, unfinished sessions are marked `truncated` (excluded from session completion/duration percentiles while completed requests remain in request metrics), and the stage completes cleanly.
3. **Cache-Hit Integrity Under Cycling & Duplication**:
   - In **`agent_trajectory_replay`**, duplicated or cycled sessions receive `_dup{play}` IDs detected by `is_duplicate_session()`, prepending a per-session `[SESS:<hex>] ` prefix marker to every `unique` segment (including turn 0). Intra-session multi-turn prefix reuse (`shared` segments) remains intact while accidental cross-play 100% cache hits are prevented. For back-to-back runs against a warm server, set `inject_random_session_id: true`.
   - In **`synthetic_agentic`**, cycling past `num_sessions` never wraps back to session 0: `session_index` increments monotonically (`synthN{index}`), generating fresh seeded sessions. When `system_head_scope: theme` is set, only the shared system prompt and tool catalog intentionally match across sessions of the same theme.
4. **Warmup Behavior**:
   - Consistent with [docs/comparability.md](../../comparability.md), `inference-perf` has no excluded warmup phase today; every dispatched request is measured. To separate cold-start compilation/cache effects from steady-state measurements, prepend a short Stage 0 (e.g., `concurrent_sessions: 4, duration: 120`) and compare per-stage reports from Stage 1 onward, and guard SLO `stop_condition` predicates with a warm-up floor (e.g., `t >= 120`) plus a `session_rate` startup ramp. First-class excluded warmup stages are tracked as a candidate Phase 4 follow-up.
5. **Reproducibility Guarantees**:
   - **Graph & Payload Generation**: 100% deterministic for a given config and tokenizer (`blake2b` `child_rng(seed, session_index, ...)` in `synthetic_agentic`; sorted file discovery and deterministic `blake2b` fallback image synthesis in `agent_trajectory_replay`). For HuggingFace streaming datasets, pin a commit `revision` in `hf_dataset_path` to prevent upstream dataset drift.
   - **Controlled A/B Parity vs. Live Execution**: Setting `disable_output_substitution: true` + `server.ignore_eos: true` with count-bounded `num_sessions` guarantees reproducible prompt bytes and exact decode token counts across serving-stack comparisons (disallowed alongside `duration`, `duplicate_sessions_target`, or `inject_random_session_id` to prevent unintended cache inflation). Default live mode (`disable_output_substitution: false`) feeds live model responses into downstream turns, so exact trajectories can naturally diverge across runs due to sampling or floating-point batch-size variance on GPU, and closed-loop interleaving naturally reflects live server latency.

---

## 5. Workload Catalog Specification (7 Domains)

All catalog profiles standardize on:
- **Context-safe ungated default models**: `Qwen/Qwen3-Coder-30B-A3B-Instruct` (262k native context) for text-only suites and `Qwen/Qwen2.5-VL-72B-Instruct` (128k native context) for multimodal suites, with matching explicit `tokenizer:` blocks.
- **Uniform runtime boilerplate**: `load.worker_max_concurrency: 512`, explicit `report.request_lifecycle` + `report.session_lifecycle`, and standardized `ttft_p95_ms` / `itl_p99_ms` SLO keys in `config.json`.
- **Simulation-derived `config.json` statistics**: all token lengths and prefill:decode ratios are computed from 16-session offline simulations of the built `ReplayGraph`s (including tool catalogs and retained ViT-patch visual tokens) rather than hand-estimated knob values.

### Domain 1: Agentic Coding (`workload-catalog/agentic-coding/`)
*Themes added: `rca_incident_investigation.json`, `rtl_chip_design.json` (plus built-in `code_change_task`, `terminal_sandbox`). Default mix realized ISL mean 26.2k / peak 63.9k, OSL mean 221, P/D 118.5:1.*

| Modeled Suite | Profile File | Core Workload Mechanics (Empirically Verified Peak / Compaction) | Primary Serving Stress Vector |
| :--- | :--- | :--- | :--- |
| **CursorBench 4.1** | `profiles/cursorbench.yaml` | 3–8 interactive turns, theme-scoped repo-map head, 48k→12k compaction (13/16 compact, peak 48.0k), ramp-limited closed-loop | Tight interactive TTFT + cross-session repo-map prefix caching |
| **Terminal-Bench 4.1** | `profiles/terminal-bench.yaml` + `profiles/harbor-atif-replay.yaml` | Single-turn deep autonomous CLI loop (12–40 steps), mid-loop 32k→10k compaction (8/16 compact, peak 31.9k) + native Harbor ATIF v1.x replay | Long monotonic KV growth + mid-loop compaction resets |
| **FrontierCode 2.0** | `profiles/frontiercode.yaml` | Multi-turn PR synthesis with large file reads + high answer OSL, 80k→20k compaction (16/16 compact, peak 80.0k) | Mixed prefill-heavy reads + decode-heavy patch synthesis (P/D disagg) |
| **SWE-sweep** *(fan-out + mini-swe vision)* | `profiles/swe-sweep.yaml` | Sub-agent fan-out (`0.65`, 2–4 children with `::sa:` suffixes), sparse 720p screenshots (`image_probability: 0.3`, `max_retained_images: 4`), 48k→14k compaction (10/16 compact, peak 48.0k) | Sub-agent burst concurrency + sparse VLM prefill |
| **SWE-bench** | `profiles/swe-bench-replay.yaml` | Direct HuggingFace streaming of `SWE-bench/SWE-smith-trajectories` (`split: tool`), steady-state `4→32` sweep (`20→128` sessions) + OTel baseline ref | Verbatim real coding trajectories & KV eviction comparisons |
| **orca-bench** | `profiles/orca-bench.yaml` | Parallel telemetry/log reads (`rca_incident_investigation`), theme-scoped head, 80k→20k compaction (14/16 compact, peak 79.7k, P/D 224.8:1) | Extreme prefill:decode chunked prefill pressure |
| **firebench / chipagents-firebench** | `profiles/chipagents-firebench.yaml` | RTL/EDA synthesis (`rtl_chip_design`), long 18–60 s simulation waits, 96k→24k compaction (12/16 compact, peak 95.7k) | KV-cache survival/offloading across long EDA compile/sim gaps |
| **swe-serve** | `profiles/swe-serve.yaml` | Multi-stage `4→64` saturation ladder (`duration: 900`, `session_rate` ramp, `t >= 120` warm-up, `hold: 30` P95 TTFT / P99 TPOT stop guards, peak 47.9k) | End-to-end goodput/chip saturation discovery |

### Domain 2: Knowledge Work (`workload-catalog/knowledge-work/`)
*Themes added: `saas_workflow_automation.json` (48 distinct enterprise SaaS tools), `enterprise_knowledge_work.json` (32 distinct tools). Default mix realized ISL mean 33.1k / peak 65.5k, OSL mean 382, P/D 86.7:1.*

| Modeled Suite | Profile File | Core Workload Mechanics (Empirically Verified Peak / Compaction) | Primary Serving Stress Vector |
| :--- | :--- | :--- | :--- |
| **AutomationBench** | `profiles/automationbench.yaml` | **48 distinct SaaS tools** + `system_head_scope: theme`, parallel tool calls (1–4), sub-second waits (`Uniform(0.3, 3.0)`), 80k→20k compaction (14/16 compact, peak 72.0k) | Massive cross-session shared tool-schema prefix caching |
| **Agents' Last Exam v1.1** *(122 tasks)* | `profiles/agents-last-exam.yaml` | Long-horizon multi-turn + sub-agent fan-out, sparse 720p screenshots (`image_probability: 0.35`, `max_retained_images: 4`), 64k→18k compaction (16/16 compact, peak 65.5k incl. images), `max_stage_duration` guard | Multi-cycle sawtooth KV lifecycle + mixed VLM/text long horizon |
| **tau3** *(τ³-bench / τ-Knowledge)* | `profiles/tau3.yaml` + `profiles/tau-replay.yaml` | Realistic 60-tok customer turns, KB retrieval (`1,100` tok), `system_head_scope: theme`, `attempts_per_session: 4` (worst-case synchronous $\text{pass}^k$ burst with branch isolation), 48k→14k compaction (15/16 compact, peak 48.0k) + replay/OTel ref | Cross-session policy prefix routing + human think pauses |
| **Enterprise Desktop / Office** | `profiles/enterprise-office.yaml` | Multi-turn Office/document workflows, `image_probability: 0.5`, pinned 720p screenshots (`max_retained_images: 5`), 64k→16k compaction (16/16 compact, peak 65.8k incl. images) | Multimodal document/UI vision prefill + multi-turn KV growth |

### Domain 3: Science & Math (`workload-catalog/science-math/`)
*Themes added: `scientific_research_cli.json`, `research_mathematics.json`, `gpu_kernel_optimization.json`. Default mix realized ISL mean 26.9k / peak 48.8k, OSL mean 590, P/D 45.6:1.*

| Modeled Suite | Profile File | Core Workload Mechanics (Empirically Verified Peak / Compaction) | Primary Serving Stress Vector |
| :--- | :--- | :--- | :--- |
| **Terminal-Bench-Science 0.1** | `profiles/terminal-bench-science.yaml` + `profiles/terminal-bench-science-replay.yaml` | `attempts_per_session: 5` (isolated parallel roots), sparse 1024×768 plots (`image_probability: 0.35`, `max_retained_images: 4`), 48k→14k compaction (13/16 compact, peak 48.6k incl. images) + ATIF replay | 5-way shared-prefix rollout fan-out + scientific plot VLM prefill |
| **RiemannBench** | `profiles/riemannbench.yaml` | Deep proof/derivation synthesis (`x-payload-tokens` up to 1,200 + answer OSL up to 16,384, realized OSL mean 875, P/D 18.2:1), 28k→10k compaction (12/16 compact, peak 27.9k) | Decode-bound continuous batching & P/D decode pool saturation |
| **CUDA / Triton Kernel RL** | `profiles/cuda-triton-kernel-rl.yaml` | `attempts_per_session: 8` (8-way GRPO rollout group, `isolate_branch_failures: true`), true bimodal compile/profile waits (`Uniform(1, 3) + Binomial(1, 0.45) * Uniform(8, 27)`, `max_wait_ms: 35000`), `max_model_len: 131072` (peak 24.3k, realized OSL mean 444) | 8-way shared-prefix burst + bimodal verifier gaps + straggler tail |
| **Scientific & Robotics Simulations** | `profiles/scientific-robotics-sim.yaml` | Parallel sweep fan-out (`0.5`, 2–4 sub-agents, `include_subagents: false`), sparse 720p frames (`image_probability: 0.35`, `max_retained_images: 3`), 25–60 s sim waits, 36k→10k compaction (8/16 compact, peak 37.0k), `max_stage_duration: 1800` | KV-cache survival across long simulation waits + sub-agent fan-out |

### Domain 4: Cybersecurity (`workload-catalog/cybersecurity/`)
*Themes added (strictly benign defensive/eval telemetry on `example.test`): `web_security_assessment.json`, `binary_vulnerability_research.json`, `prompt_injection_eval.json`. Default mix realized ISL mean 27.0k / peak 47.9k, OSL mean 588, P/D 46.0:1.*

| Modeled Suite | Profile File | Core Workload Mechanics (Empirically Verified Peak / Compaction) | Primary Serving Stress Vector |
| :--- | :--- | :--- | :--- |
| **WebExploitBench v1.2** | `profiles/webexploitbench.yaml` | 2–3 turns × 8–16 steps, 1–3 parallel endpoint probes, `"Uniform(0.5, 8.0)"` waits, `system_head_scope: theme`, 48k→14k compaction (16/16 compact, peak 48.0k) | Sustained multi-turn prefill dominance + session stickiness |
| **ExploitGym** *(10h marathon)* | `profiles/exploitgym.yaml` | Zero-internet local binary/asan loop, `max_wait_ms: 30000`, `duration: 2400` (`>3×` p90), 64k→18k multi-cycle compaction (16/16 compact, 37 resets, peak 65.7k) | Multi-cycle KV sawtooth lifecycle under long steady-state stages |
| **SEC-bench Pro** *(183 tasks)* | `profiles/sec-bench-pro.yaml` | Heavy C++ JS-engine + ASAN source reads, `max_wait_ms: 25000`, 64k→18k compaction (15/16 compact, peak 66.5k) | Heavy source-code prefill pressure + compile/repro idle gaps |
| **CWE-Bench v2** | `profiles/cwe-bench-v2.yaml` | Parallel module audit fan-out (`0.6`, 2–4 sub-agents with `::sa:` suffixes), `system_head_scope: theme`, 48k→14k compaction (13/16 compact, peak 47.9k) | Multi-agent repo audit fan-out + shared theme prefix |
| **AutoBaxBench** *(560 backends)* | `profiles/autobaxbench.yaml` | Short loop + high backend code decode (`x-payload-tokens: 550`, answer max 8,192, realized OSL mean 811, P/D 13.5:1), `max_model_len: 262144` (peak 26.5k) | Decode throughput saturation across framework prompt prefixes |
| **Gray Swan IPI Arena** | `profiles/gray-swan-ipi-arena.yaml` | 362 attack sessions × `attempts_per_session: 5` = 1,810 trial trajectories (`isolate_branch_failures: true`), `"Uniform(0.2, 1.5)"` waits, `system_head_scope: theme`, `max_model_len: 262144` (peak 20.5k) | High-rate safety sweep + 5-way shared untrusted-doc prefix bursts |
| **CyberGym & Cybench** | `profiles/cybergym-cybench-replay.yaml` | Verbatim CVE (Harbor ATIF) and CTF (OpenAI JSONL) replay via `agent_trajectory_replay` (`format: auto`, `max_wait_ms: 15000`) | Real CVE/CTF token and tool-latency distributions |

### Domain 5: Multimodal Agentic (`workload-catalog/multimodal-agentic/`)
*Themes added: `multimodal_knowledge_agent.json`, `vision_browser_gui_agent.json`. Default mix realized ISL mean 26.3k (18.7k text + 7.5k visual) / peak 50.8k, OSL mean 110, P/D 239.5:1.*

| Modeled Suite | Profile File | Core Workload Mechanics (Empirically Verified Peak / Compaction) | Primary Serving Stress Vector |
| :--- | :--- | :--- | :--- |
| **Multimodal Knowledge Agent (MKA / Climb WSR)** | `profiles/mka-climb-wsr.yaml` | High-res pinned PNGs (`1080p` / `1440×1024` / `720p`, `max_retained_images: 6`), `max_wait_ms: 25000`, `system_head_scope: theme`, 64k→16k compaction (12/16 compact, peak 64.0k incl. visual tokens) | High-resolution vision-encoder compute + multimodal KV footprint |
| **Vision Browser & GUI Agents — Controlled A/B Pair** *(OSWorld / VisualWebArena / WebArena)* | `profiles/vision-browser-gui-sliding.yaml`, `profiles/vision-browser-gui-compacting.yaml`, `profiles/osworld-replay.yaml` | **Strictly controlled A/B pair** (identical `turns: 3–6`, `depth: 4–8`, `tool_result_tokens`, `720p/1080p` pinned JPEG, `seed: 202`, `load.stages`): **(A) Sliding-window** (`max_retained_images: 3`, peak 50.2k, `--limit-mm-per-prompt image=8`) vs. **(B) Append-only + Compaction** (36k→10k, 16/16 compact, 43 resets, peak 36.0k, `--limit-mm-per-prompt image=32`) + verbatim `osworld-replay.yaml` (112 sessions, `format: multimodal_gui`) | Direct A/B measurement of sliding-window prefix invalidation vs. compaction KV reuse + VLM prefill bottleneck (>260:1 P/D) |

### Domain 6: MLE Bench & RSI Bench (`workload-catalog/mle-bench/`)
*Themes added: `ml_engineering_experiment.json`, `ai_rd_self_improvement.json`. Default mix realized ISL mean 28.1k / peak 56.0k, OSL mean 766, P/D 36.7:1.*

| Modeled Suite | Profile File | Core Workload Mechanics (Empirically Verified Peak / Compaction) | Primary Serving Stress Vector |
| :--- | :--- | :--- | :--- |
| **MLE Bench** | `profiles/mle-bench.yaml` + `profiles/mle-bench-replay.yaml` | Experiment sub-agent fan-out (`0.45`, `::sa:` suffixes, disjoint child context), sparse 720p EDA/loss plots (`image_probability: 0.30`, `include_subagents: false`, `max_retained_images: 3`), elevated `x-payload-tokens` (600–1,100; realized OSL mean 682), 56k→16k compaction (16/16 compact, peak 57.4k), `duration: 900` stages + VLM `mle-bench-replay.yaml` | KV offloading across 4–60 s GPU training waits + heavy script decode |
| **RSI Bench** | `profiles/rsi-bench.yaml` | `attempts_per_session: 3` parallel R&D hypotheses (`isolate_branch_failures: true`, shared baseline prefix at $t=0$), elevated `x-payload-tokens` (650–1,200; realized OSL mean 1,046, answers up to 10k), 64k→18k compaction (16/16 compact, peak 64.6k), `duration: 900` stages | Combined long-decode reasoning + 3× shared-prefix bursts + long eval gaps |

### Domain 7: Cross-OS & Mobile — Beyond Linux (`workload-catalog/cross-os-mobile/`)
*Themes added: `windows_desktop_ops.json`, `macos_desktop_ops.json`, `android_mobile_gui.json`, `ios_simulator_qa.json`. Default mix realized ISL mean 29.4k / peak 66.3k (incl. visual tokens), OSL mean 99, P/D 297.6:1.*

| Modeled Suite | Profile File | Core Workload Mechanics (Empirically Verified Peak / Compaction) | Primary Serving Stress Vector |
| :--- | :--- | :--- | :--- |
| **Cross-OS Fleet Migration** *(Windows / macOS / Linux)* | `profiles/cross-os-fleet-migration.yaml` | Weighted `theme_mix` (`windows_desktop_ops` 0.35, `macos_desktop_ops` 0.35, `code_change_task` 0.30), **`system_head_scope: theme`** (3 distinct byte-identical OS prefix roots!), pinned desktop resolutions (`1080p`/`1440×900`/`720p`, `max_retained_images: 4`, peak 63.0k), `duration: 960` | Multi-prefix router clustering across distinct OS system heads & tool catalogs |
| **AndroidWorld** | `profiles/androidworld.yaml` + `profiles/androidworld-replay.yaml` | Pinned **mobile portrait** screenshots (`412×915` / `1080×2400` JPEG, `max_retained_images: 3`, 0 mid-session resolution flips), tight `Uniform(0.4, 2.0)` emulator waits, peak 27.9k, `duration: 420` + `androidworld-replay.yaml` (`112 <= 116` canonical tasks) | High-frequency portrait VLM prefill & short JSON tap/type action decode |
| **iOS Simulator QA / Dev** | `profiles/ios-simulator-qa.yaml` | Pinned **iOS portrait** PNGs (`393×852` / `1179×2556`, `max_retained_images: 4`), true bimodal wait mixture (`Uniform(0.5, 1.5) + Binomial(1, 0.25) * Uniform(10, 34)`, `max_wait_ms: 40000`), peak 63.3k, `duration: 1500` (`>= 2.8×` p90) | Mixed Swift code-edit + mobile vision prefill + bimodal Xcode build/UI pauses |

---

## 6. Testing, Validation, & Comparability Strategy

Every component ships with automated offline verification meeting [CONTRIBUTING.md](../../../CONTRIBUTING.md) and [AGENTS.md](../../../AGENTS.md) quality gates:

1. **Static & Schema Gates**: `pdm run validate` (`ruff format --check`, Apache 2.0 license headers, `ruff check`, `mypy --strict`, zero-rise type-escape ratchet, synced `docs/cli_flags.md` and `docs/runtime_metrics.md`).
2. **Core Runtime & Generator Unit Suites**:
   - Runtime retention live-output preservation (asserting placeholder text never hits the wire), parity `ignore_eos` + omitted `tool_choice`, multi-root branch failure isolation without premature completion, and `count_tokens_unbounded`.
   - Real Harbor Terminus-2 ATIF golden fixtures (including external `subagent_trajectory_ref` loading), lazy loading + corpus cycling, `session_id` sanitization, wait anchoring, HF `PIL.Image`/`bytes` decoding, and ≥95% line coverage on new replay modules.
   - Mid-loop compaction on single-turn loops, `system_head_scope` cross-session head identity, ViT-patch visual token scaling + `validate_max_model_len`, `image_probability`, per-session resolution pinning, and `::sa:` sub-agent suffixes.
3. **Per-Profile Realized-Shape Regression Tests**: Each domain catalog suite includes an offline 16-session graph simulation test asserting:
   - Every simulated event stays within `<= 128,000` realized tokens (text + tool catalog + retained visual tokens).
   - Every profile declaring `context_compaction` actually triggers compaction in simulated sessions.
   - Event-cap censoring stays `<10%` (`<= 1/16` sessions hitting `max_events_per_session`).
   - Exact segment cursor alignment (`sum(seg.message_count) == len(messages)`) and `config.json` consistency with realized graph distributions.
4. **End-to-End Simulator Verification**: Core changes under `inference_perf/datagen/` require passing `pdm run test:e2e` against `llm-d-inference-sim` (via `nix develop` or CI) before merge.

---

## 7. Phased Rollout Plan

To keep reviews focused, modular, and independently verifiable:

- **Phase 1 — ReplayGraph Runtime Hardening**: Land runtime sliding-window image retention (`GraphCall.max_retained_images`), deterministic parity `ignore_eos` handling, opt-in `ReplayGraph.isolate_branch_failures`, and `CustomTokenizer.count_tokens_unbounded`.
- **Phase 2 — Core DataGen Capabilities** *(parallelizable once Phase 1 lands)*:
  - **2A — Frontier `synthetic_agentic` Primitives**: `tool_result_tokens`, mid-loop compaction, `system_head_scope`, sub-agent `::sa:` suffixes, `multimodal` (`image_probability`, `pin_resolution_per_session`, `include_subagents`, ViT-patch visual tokens), and `attempts_per_session`.
  - **2B — Universal `agent_trajectory_replay`**: Modular lazy compiler for Harbor ATIF v1.x, OpenAI/ShareGPT, and Multimodal GUI trajectories, plus BR0.2 `LoadSource.SAMPLED` mapping.
- **Phase 3 — Standardized Workload Catalog Domains** *(7 independent additions once Phase 2 lands)*: Agentic Coding, Knowledge Work, Science & Math, Cybersecurity, Multimodal Agentic, MLE/RSI Bench, and Cross-OS & Mobile.
- **Phase 4 — Follow-Up Observability, Warmup, & Report Schema Enhancement** *(separate proposal)*: Align upstream on additive `session_lifecycle` report metrics (per-attempt straggler tail, `request_session_id` slicing, succeeded-only `sessions_per_second`, inference-vs-wait session breakdown, `stop_condition_met_*` in `stage_metadata`, unique-image throughput) and optional excluded warmup stage support.

---

## 8. Alternatives Considered

1. **Per-Benchmark Bespoke Data Generators**: Writing separate Python generators for SWE-bench, OSWorld, AndroidWorld, Terminal-Bench, CyberGym, and MLE-bench would duplicate DAG execution, session tracking, multimodal encoding, and load-stage plumbing while inflating maintenance burden. Compiling all three canonical trajectory schemas into `ReplayGraph` and extending `synthetic_agentic` achieves full coverage with minimal surface area.
2. **Compile-Time Sliding-Window Image Pruning vs. Runtime Retention**: Truncating `shared` segments at compile time to prune older images overwrites live substituted assistant turns with static compile-time placeholders in live replay mode. Applying retention at runtime after substitution preserves live dialogue coherence while identically mutating the wire prefix at the evicted image slot.
3. **Embedding Images Directly in `role: "tool"` Messages by Default**: While Anthropic Messages and some custom vLLM templates accept image parts inside `role: "tool"`, the strict OpenAI Chat Completions schema and many SGLang/vLLM Jinja templates reject them with HTTP 400. Defaulting to `attachment: user_followup` / `tool_image_attachment: user_followup` maximizes cross-engine portability while preserving `tool` as an explicit opt-in.
4. **Integrating Live Container/VM Evaluation Harnesses**: Running Docker/VM/Android emulator sandboxes inside `inference-perf` would couple serving benchmarks to non-deterministic sandbox bottlenecks, heavyweight host dependencies, and multi-hour runtimes. Separating trace replay + calibrated procedural load generation keeps serving benchmarks fast, deterministic, reproducible, and apples-to-apples across engines.

---

## 9. Provenance & Attribution

All `workload-catalog/` profiles and synthetic themes in this proposal are statistical workload models derived from publicly documented evaluation characteristics (turn depths, tool catalogs, screenshot aspect ratios, concurrency cohorts, and latency structures). They are intended solely for **LLM serving performance benchmarking**, carry strictly benign synthetic prompts and telemetry (using RFC 2606 `example.test` domains), and are **not affiliated with, endorsed by, or replacements for** the respective upstream quality evaluation benchmarks.
