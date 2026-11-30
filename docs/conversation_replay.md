# Conversation Replay

Benchmark agentic, multi-turn workloads where N conversations run concurrently and each
conversation's turns run sequentially as fast as the server will serve them. Conversations are
generated in memory from configurable token-length distributions (no trace files required) and
deterministically seeded for reproducible A/B comparisons.

## Table of Contents

- [When to use conversation replay](#when-to-use-conversation-replay)
- [Quick Start](#quick-start)
- [Configuration Guide](#configuration-guide)
- [Length expressions](#length-expressions)
- [Tool call latency simulation](#tool-call-latency-simulation)
- [Router session affinity](#router-session-affinity)
- [How it fits together](#how-it-fits-together)

## When to use conversation replay

The question this data generator is built to answer is:

> *How many concurrent multi-turn conversations can my deployment sustain?*

Use this when you want to benchmark tool-calling / agent-style LLM workloads and:

- Conversations have many turns (tens per conversation) and accumulating context
- You want concurrency-bound dispatch (N active conversations, fill as slots free), not a fixed QPS
- You want synthetic, parameterized input — no recorded traces
- You want reproducibility (same seed → identical input)

If instead you have recorded OpenTelemetry traces and want to replay their dependency graph
(parallel tool calls, branches, fan-outs), use [OTel Trace Replay](./otel_trace_replay.md). If
you want single-turn random prompts at a fixed QPS, use `shared_prefix` or `synthetic`.

## Quick Start

```yaml
load:
  type: concurrent
  stages:
    - num_requests: 2000
      concurrency_level: 5
    - num_requests: 2000
      concurrency_level: 10
    - num_requests: 2000
      concurrency_level: 20

api:
  type: completion

server:
  type: vllm
  model_name: Qwen/Qwen3-8B
  base_url: http://0.0.0.0:8000
  ignore_eos: true

tokenizer:
  pretrained_model_name_or_path: Qwen/Qwen3-8B

data:
  type: conversation_replay
  conversation_replay:
    seed: 42
    num_conversations: 200
    shared_system_prompt_len: 8359
    dynamic_system_prompt_len: "floor(Min(Max(Normal(14000, 15000), 5000), 45000) + 1/2)"
    turns_per_conversation: "floor(Min(Max(Normal(38, 6), 25), 57) + 1/2)"
    input_tokens_per_turn: "floor(Min(Max(LogNormal(6.737, 1.147), 64), 24000) + 1/2)"    # mean ~1650, heavy right tail
    output_tokens_per_turn: "floor(Min(Max(LogNormal(6.183, 0.613), 62), 3600) + 1/2)"    # mean ~585
```

The `concurrent` load type plus `preferred_worker_id` ensures each conversation is pinned to a
worker so its turns run strictly in order.

For conversation replay, `concurrency_level` counts active conversations rather than only HTTP
requests currently on the wire. A conversation keeps its slot while simulated tool work runs, and
its next turn is dispatched as soon as that delay finishes. Every stage's `concurrency_level` must
be less than or equal to `num_conversations`.

A conversation replay stage may also leave `concurrency_level` out entirely, in which case it
defaults to `data.conversation_replay.num_conversations`: the stage runs the whole pool, one
active conversation per blueprint. Naming the field explicitly runs fewer conversations at once;
the slot rotation described below still reaches the whole pool.

When concurrency is smaller than the blueprint pool, each execution slot keeps its current
blueprint until all of that conversation's turns finish. It then takes the next available blueprint
its worker's own token stream named and returns its previous blueprint to the back of that queue.
Newly named blueprints enter at the front, ahead of recycled ones, so a one-turn pool can open
every blueprint on its first pass through the token stream. A slot taking its first conversation
keeps its own blueprint only if it is free; otherwise it takes an available one and follows that
blueprint's system prompt. Either way the new conversation opens a fresh session with a new ID and
no history from the slot's previous conversation. With enough completed requests, this exercises
the whole pool rather than repeatedly replaying an initial subset. Short runs may stop before every
blueprint completes; completion order and variable turn counts also mean blueprint request counts
need not be equal.

A worker only ever runs blueprints named by the requests routed to it, so this pool follows the
existing `preferred_worker_id` routing rather than tracking a second, separately computed
partition. When `num_workers` divides `num_conversations` those pools are disjoint; when it does
not, routing itself already hands one worker tokens for more than one blueprint share, and the
pool simply mirrors that. When every blueprint a worker can reach is already active, a completed
slot reuses its own blueprint because nothing else is free. Each stage resets this scheduling
state, and a blueprint first reached in a later stage picks up that stage's shared system prompt.
Tool latency continues to occupy the conversation's slot before the next turn or rollover.

For example, the `batch-summarization-rag` catalog sweep has 30 one-turn blueprints and concurrency
6/12/18/24/30 on one worker. Every stage can exercise all 30 with sufficient requests, including
the lower-concurrency stages; changing concurrency no longer deliberately truncates the pool.

## Configuration Guide

All fields live under `data.conversation_replay`:

Every distribution field below also accepts an [expression](./expressions.md) string.
Token and turn counts are whole numbers, so their expressions must be too (see
[Whole numbers](./expressions.md#whole-numbers)). `tool_call_latency_sec` takes fractional seconds.
With `max_model_len` set, `output_tokens_per_turn` needs a finite upper bound (see
[Value ranges](./expressions.md#value-ranges)), so cap an unbounded expression with `Min(...)`.

<!-- checked-example -->
```yaml
data:
  type: conversation_replay
  conversation_replay:
    turns_per_conversation: "Min(1 + Poisson(29), 57)"
    input_tokens_per_turn: "floor(Min(Max(LogNormal(7, 1), 1), 24000))"
    output_tokens_per_turn: "floor(Uniform(62, 3600))"
    tool_call_latency_sec: "Uniform(0.1, 0.4)"
    max_model_len: 32768
```

| Field | Type | Description |
| :--- | :--- | :--- |
| `seed` | int | RNG seed. Same seed → identical conversations, prompts, and turn lengths. |
| `num_conversations` | int | Number of conversation blueprints to pre-generate and cycle through. Each active conversation has its own `LocalUserSession`; concurrency is driven by the `concurrent` load type. |
| `shared_system_prompt_len` | int | Tokens in the fixed prefix shared across all conversations. Useful for exercising prefix caching. |
| `dynamic_system_prompt_len` | [length expression](#length-expressions) | Per-conversation suffix appended to the shared prefix. Makes each conversation's system prompt unique. |
| `turns_per_conversation` | [length expression](#length-expressions) | How many user turns each conversation will issue before being recycled. |
| `input_tokens_per_turn` | [length expression](#length-expressions) | User-message token length per turn. |
| `output_tokens_per_turn` | [length expression](#length-expressions) | Target `max_tokens` per assistant turn. |
| `tool_call_latency_sec` | [length expression](#length-expressions) | Optional: simulated tool-call delay between turns, in seconds. See below. |

Any of these may be omitted; sensible per-field defaults are used when absent.

## Length expressions

Each sizing field takes a bare number (a fixed value) or an [expression](./expressions.md) string drawn
once per conversation or per turn: `"floor(Min(Max(Normal(38, 6), 25), 57) + 1/2)"` is a normal clamped to `[25, 57]`,
`"floor(Min(Max(LogNormal(6.7, 1.1), 1), 24000))"` a heavy right tail capped at 24000, `"floor(Uniform(62, 3600))"` flat over
that range. Token and turn counts must be provably whole numbers (see [Whole numbers](./expressions.md#whole-numbers)); `tool_call_latency_sec` keeps fractions. The legacy
`{type, min, max, mean, std_dev}` block still loads with a warning that shows the expression to use
instead, see [Legacy distribution blocks](./expressions.md#legacy-distribution-blocks).

All sampling is seeded by the top-level `seed`, so runs are fully reproducible.

## Tool call latency simulation

Set `tool_call_latency_sec` to model the time an agent spends *between* LLM calls — typically
waiting on tool execution (DB lookup, API call, etc.):

```yaml
tool_call_latency_sec: "Min(Max(LogNormal(1.856, 0.668), 1), 30)"   # mean ~8s, clamped to [1, 30]
```

After each assistant response, the conversation sleeps for the sampled number of seconds
before releasing its session lock and starting the next turn. The sleep is async: the GPU
remains free to serve other concurrent conversations during the wait. The sleeping conversation
still occupies one configured conversation slot, so server-side HTTP concurrency can be lower
than `concurrency_level` while tools are running.

Omit `tool_call_latency_sec` (or set it to `0`) to measure
pure back-to-back GPU throughput.

## Router session affinity

When benchmarking through a router that implements token-based session affinity — such as the
[llm-d-router session affinity plugins](https://github.com/llm-d/llm-d-router/tree/main/pkg/epp/framework/plugins/scheduling/scorer/sessionaffinity)
— set `api.session_token_header_key` so each conversation replays the router's session token on
its later turns:

```yaml
api:
  type: chat
  session_token_header_key: x-session-token  # header carrying the router's session token
```

The first turn of a conversation goes out without the header, the router picks an endpoint and
returns the token, and every later turn of that conversation carries it so the router keeps the
whole conversation on the same endpoint. See
[Router Session Affinity](otel_trace_replay.md#router-session-affinity) for the full description.

## How it fits together

- **Data gen**: `ConversationReplayDataGenerator` pre-generates `num_conversations`
  blueprints at startup. Each blueprint owns a `LocalUserSession` (registered in the shared
  session registry) that enforces turn-by-turn ordering.
- **Load type**: use `load.type: concurrent`. Queue tokens are pinned to workers via
  `preferred_worker_id`; each worker dispatches a ready conversation when capacity opens, so a
  slow conversation cannot block another ready conversation's next turn.
- **Recycling**: when a conversation exhausts its turns, the slot resets (fresh session,
  next available worker-owned blueprint, or the same blueprint when the pool is fully active)
  and starts from the beginning — letting a stage run as long as
  `num_requests` demands without running out of work.
- **Safety reset**: if a session's accumulated context exceeds ~2.7 M characters (≈225 K
  tokens, near typical `max_model_len` limits), the session is reset rather than letting the
  server reject the request.
