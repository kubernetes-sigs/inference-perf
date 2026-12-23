# Inference Performance Metrics Definition

This document outlines the key metrics used for evaluating performance, their definition and how they are calculated.

For the Prometheus metrics inference-perf exports about its own runtime (as opposed to the benchmark result metrics defined here), see [runtime_metrics.md](./runtime_metrics.md).

## Throughput

| Metric | Formula | Unit | Used For
| :--- | :--- | :--- | :---
| **Output tokens / second** | `total output tokens / time in seconds` | tokens / second | Calculating output token throughput of the inference server
| **Input tokens / second** | `total input tokens / time in seconds` | tokens / second | Calculating input token throughput of the inference server
| **Requests / second** | `total requests completed / time in seconds` | qps | Calculating request throughput of the inference server

---

## Latency

| Metric | Formula | Unit | Used For
| :--- | :--- | :--- | :---
| **Time per request (e2e request latency)** | `request completion time - request send time` | seconds per request | Calculating how long a request takes to complete
| **Time to first token (TTFT)** | `time first non empty output token received - request send time` | ms | Calculating the time it takes the server to produce the first token of the response, reasoning, tool names, and arguments included
| **Time to first output token (TTFO)** | `time first non empty non-reasoning token received - request send time` | ms | Calculating the time it takes for the user to receive the first token of the answer, after any reasoning. Includes answer text, tool names, and tool arguments; absent for reasoning-only turns
| **Time per output token (TPOT)** | `(last token time - first token time) / (output tokens - 1)` | ms per output token | Calculating the average time it takes for the user to receive successive tokens after the first token
| **Normalized time per output token** | `e2e request latency / output tokens` | ms per output token | Normalizing the request latency at the output token level for comparing different use cases
| **Inter Token Latency (ITL)** | `time between output token generation within a request` | ms per output token | Calculating the time it takes for the user to receive successive tokens after the first token, but at a more granular level than TPOT which averages the token latency within a request

The ms units are what the CLI summary table shows. The JSON reports record every latency in seconds.

### Reasoning models

Reasoning models stream their reasoning on a separate channel (`reasoning` or
`reasoning_content` on OpenAI-compatible servers, `reasoning` when a server sends both,
`thinking` blocks on the Anthropic Messages API) before the answer. The server generates
and counts those tokens like any other, so TTFT, TPOT, ITL and output token counts include
them. TTFT is the time to the first generated token, which can be reasoning, text, tool names, or tool arguments.
TTFO is the time to the first non-reasoning token, including a tool call as the answer
to an agentic turn. The gap between TTFT and TTFO is the reasoning before that output.

A reasoning model served without a reasoning parser sends its reasoning inside the content,
usually wrapped in `<think>` tags. The reasoning then counts as content: TTFO equals TTFT.
Compare runs with and without the server's reasoning parser with that in mind.

---

## Price/Performance

| Metric | Formula | Unit | Used For
| :--- | :--- | :--- | :---
| **$ per million output tokens*** | `((accelerator $ / second) / (output tokens / second)) * 1M` | $ | Calculating the cost to serve million output tokens
| **$ per million input tokens*** | `((accelerator $ / second) / (input tokens / second)) * 1M` | $ | Calculating the cost to serve million input tokens
| **Throughput / $** | `(output tokens / second) / (accelerator $ / second)` | million output tokens | Calculating the performance to price ratio to get the throughput we are able to achieve for the cost spent

*\*Note: input and output token cost might need to be divided in mixed-batching cases since they are handled together by the server, using some factor like 1:4 for cost to generate input vs output tokens.*

---

## Token Accounting and Provenance

Every token count in a report comes from one of two places. The **server** reports `usage` on
the response; the **client** tokenizes the prompt it sent and the text it received. The two
disagree in practice, because of tokenizer revision differences, chat-template and tool-schema
overhead the client does not model, and streamed text re-encoded in fragments. The report
therefore keeps both and records which is which.

| Field | Source | Notes |
| :--- | :--- | :---
| `prompt_tokens` | server `usage.prompt_tokens`, client tokenization when the server reports none | Resolved per request while the response is processed. Supersedes `prompt_len`. For `anthropic_messages`, the sum of `usage.input_tokens`, `cache_read_input_tokens` and `cache_creation_input_tokens` |
| `prompt_tokens.cached` / `.uncached` | server `usage.prompt_tokens_details`, `usage.cache_read_input_tokens` for `anthropic_messages` | Absent when the server does not report the detail |
| `output_len` | client | Client re-tokenized text, reasoning, tool names, and tool-call arguments; each channel and each assembled call counted separately, without special tokens |
| `output_tokens` | server `usage.completion_tokens` / `usage.output_tokens`, client `output_len` when the server reports none | Server-side this is an exact count of decode steps |
| `client_fallback_requests` | n/a | Per side (`prompt`, `output`), how many successful requests carry a client count because the server reported none. Counts requests, not tokens. Nonzero means that distribution mixes sources |
| `token_count_mismatches` | n/a | Streamed turns without tool calls whose per-chunk client count differs from server usage |
| `tool_token_count_mismatches` | n/a | Streamed tool turns whose per-chunk client count differs from server usage by more than both 16 tokens and 25% of the larger count. Exact, with no tolerance, for turns that returned token ids |
| `requests_with_token_ids` | n/a | How many successful requests returned token ids, so their timeline and mismatch check use the ids. 0 unless `api.return_token_ids` is set and the server supports it, or `api.type` is `vllm_generate` or `tgi_generate` with `api.streaming: true` |

Usage keys differ by API: OpenAI-compatible servers report `prompt_tokens` and
`completion_tokens`, the Anthropic Messages API reports `input_tokens` and `output_tokens`.
Both are read.

### Which count normalizes per-token latency

TPOT, normalized TPOT, output token throughput and token goodput divide by the client-side
`output_len` by default. Setting `report.request_lifecycle.use_server_output_tokens: true`
switches them to the server count for every request where the server reported one. It resolves
that count from the same usage keys the report does, so either spelling switches the metrics.
The flag does not change `output_len` or `output_tokens` themselves, only which of the two the
per-token metrics divide by.

A stream can deliver the closing EOS as a token of its own, as with `api.type: tgi_generate` or
`api.return_token_ids: true`. `output_len` counts the visible text, so a response that stops at EOS
has one more token time than `output_len` and its default TPOT reads high: 4 visible tokens plus
the EOS at 20 ms steps give 80 ms / 3 = 26.7 ms, while ITL is 20 ms. The server count includes the
EOS, so `use_server_output_tokens: true` gives 20 ms for both.

In `per_request_lifecycle_metrics.json`, `computed_metrics.tpot_output_tokens` names the selected
count N for that request: measurable TPOT divides by N - 1 and normalized TPOT divides by N.
This exposes the count without backing it out of `request_latency / normalized_time_per_output_token`. The sibling
`computed_metrics.output_tokens` keeps the summary's meaning — server count, client fallback —
and `computed_metrics.output_len` is the client count alone, whichever way the flag is set.

### Reading a mismatch

A nonzero `token_count_mismatches` means the client timeline count differs from server
usage on a non-tool turn. Tool turns use `tool_token_count_mismatches` and the tolerance
described below. Neither counter compares the assembled `output_len` directly: fragment
boundaries can change tokenization. A
nonzero `client_fallback_requests` entry means the opposite problem: for those requests there is no
server number to compare against, and `output_tokens` is carrying the client count. Both are
worth checking before comparing runs, and before comparing against another tool (see
[comparability.md](./comparability.md)).

The CLI summary's Token Length Aggregates table labels each column with its source and reports
any fallbacks in the table caption.

### Token ids from the server

Re-tokenizing streamed text cannot see every generated token. On a tool turn the server also
generates the template wrapper around each call and an end token, and its tool parser keeps
those from the client. The count then differs from server usage for a reason that is not an
accounting bug, which is why tool turns get a tolerance.

With `api.return_token_ids: true`, a server that supports it (vLLM) returns the ids of the
tokens each streamed chunk generated, and still sends a chunk when the parser kept the text.
For a response that returned ids:

- The token timeline has one arrival time per id. Nothing is re-tokenized.
- TTFT and ITL cover tokens whose text never reached the client, so on a tool turn they
  measure generation and not parser output.
- The mismatch check compares the id count with server usage exactly. No tolerance, tool
  turns included. A tool turn still counts under `tool_token_count_mismatches`.
- `output_len` is unchanged. It stays the client's count of the visible text.

`requests_with_token_ids` says how many successful requests took this path. Read the two
mismatch counters next to it: a zero from requests that returned ids is an exact agreement,
a zero from the rest is agreement within the re-tokenized path's limits. A response without
ids falls back to re-tokenizing, request by request.

With `api.type: vllm_generate` the response is token ids only, so every streamed response
takes this path without `api.return_token_ids`, and `output_len` is the number of ids returned.
A stream that generates no tokens returns no ids either: it is a success with
`token_ids_returned` false and is not in `requests_with_token_ids`. A response whose
`usage.completion_tokens` counts tokens but that returns no ids fails with
`TokenIdsMissingError`, since as a success it would record zero output tokens.

With `api.type: tgi_generate` every streamed response takes this path as well: TGI sends one
event per generated token, the EOS included, and the timeline keeps one time per event, compared
with `details.generated_tokens`. `output_len` stays the client's count of the visible text, so the
EOS of a response that stops there is in the timeline and the server's count but not in `output_len`.

---

## Session-Based KV Cache Hit Rate

| Metric | Formula | Unit | Used For
| :--- | :--- | :--- | :---
| **kv_cache_hit_percent** | `100 × (total cached prompt tokens / total prompt tokens)` | percent (0–100) | Token-weighted cache hit rate across all sessions
| **kv_cache_hit_per_session_percent** | distribution of `100 × (session cached tokens / session prompt tokens)` | percent (0–100) | Per-session cache hit rate distribution (min/mean/max/percentiles)

Both metrics use the server-reported `prompt_tokens` as the denominator and `prompt_tokens_details.cached_tokens` as the numerator. For `anthropic_messages` they use the summed prompt size above and `cache_read_input_tokens`. Sessions where the server does not report cache information are excluded (reported as `None`, not 0%).

**Server requirement:** vLLM must be started with `--enable-prompt-tokens-details` for the server to populate `prompt_tokens_details.cached_tokens` in the usage response.

**Note on all-zero readings:** an all-zero `cached_tokens` run is ambiguous — it can mean a genuinely cold cache, or usage counters normalized to `0` by a gateway or sidecar in front of the engine (e.g. llm-d's prefill/decode sidecar, see [#818](https://github.com/kubernetes-sigs/inference-perf/issues/818)). The reported rate stays `0%` as the server sent it, and report validation flags it as a `session.cache` warning in `validation.json` suggesting verification against server-side cache metrics.

**Note:** vLLM's `cached_tokens` is block-granular — the reported value is quantized by the KV cache block size, so the hit rate may not reflect exact token-level precision.

### Tool-call output accounting

Chat Completions, Anthropic Messages, and both session replay paths count generated
text, reasoning, tool names, and tool arguments in `output_len`, independently of server usage.
Each call's name and argument fragments are assembled separately before counting.
Names and arguments are tokenized independently, without inserting separators. IDs,
protocol wrappers, and model-specific template tokens are excluded. OpenAI argument
strings retain their original spelling, including malformed or incomplete JSON.
Unary Anthropic input objects use `json.dumps(input, ensure_ascii=False)` with its
default separators. Streaming uses the received JSON fragments; the empty `{}` at
`content_block_start` is a placeholder, while a nonempty starting input is counted.
Serialization and whitespace differences can therefore change client counts between
unary and streaming responses. Server `usage` remains unchanged.

Tool-only deltas retain their arrival timestamps. TTFT starts at the first generated
text, reasoning, name, or argument token. TTFO starts at the first answer text,
tool name, or argument token, excluding reasoning. A tool-only turn has both TTFT
and TTFO; an ID-only delta establishes neither. TPOT and ITL need at least two distinct arrival times; a whole call
received at once has TTFT but no TPOT or ITL. Tokens within a chunk share its timestamp.
The per-fragment token timeline can differ from the assembled `output_len` because
fragment boundaries need not coincide with tokenizer boundaries.

`token_count_mismatches` counts exact timeline/server-count disagreements for turns
without tool calls. `tool_token_count_mismatches` counts tool turns only when
`abs(client - server) > max(16, 0.25 * max(client, server))`, using the re-tokenized timeline
count and server output usage (`completion_tokens` or `output_tokens`). Missing usage
produces neither mismatch. The separate counter and tolerance keep template-token
and fragment-tokenization differences from drowning the text-turn signal. Expected
template overhead, especially across multiple calls, can still exceed this threshold; a
nonzero count is a diagnostic, not proof of an accounting bug.
Per-request token-agreement validation uses the same absolute and relative tolerances
for streamed records marked `has_tool_calls`. It compares assembled client counts,
while the summary compares the fragment timeline, so fragmentation can still make
the findings differ. Other per-request records retain their existing relative check.
The 16-token floor covers the 13–14 token gaps measured for three single-call
outputs rendered with the [Hermes 3 tool-use template](https://huggingface.co/NousResearch/Hermes-3-Llama-3.1-8B/blob/896ea440e5a9e6070e3d8a2774daf2b481ab425b/tokenizer_config.json)
and its tokenizer (empty, short, and long arguments). This is a template check,
not a live-server calibration or a bound for every template.

Compared with earlier reports, agentic runs now include tool-only turns in TTFT, TTFO,
TPOT, ITL, and output throughput (subject to the timing requirements above).
The single-arrival timing correction also affects plain-text workloads: a one-token
response now has TTFT, and a buffered response delivered at one arrival time has
no TPOT or ITL instead of zero. Chat replay's client `output_len` no longer switches
to server usage when present. With client-based metrics, this changes throughput
and TPOT denominators; `use_server_output_tokens` still selects server counts when
available.
