# Comparing Results Across Benchmarking Tools

Two benchmarking tools pointed at the same server with their default settings do not produce
comparable numbers. The differences are in the workload each tool generates, in what each one
counts, and in what each one excludes from the measurement window, and they move headline
throughput and latency by tens of percent before the server is involved at all. In practice a
cross-tool gap is a configuration difference until proven otherwise.

This page lists what has to agree for a comparison to mean anything, and how to check that it
did. It is the user-facing half of the parity work in #481, which encodes the same rules as
runnable workload definitions.

## What has to agree

| Dimension | Why it moves the numbers |
| :--- | :---
| Output length | Sets decode work per request, so it drives output throughput, TPOT and total tokens |
| Input length | Sets prefill work, and can push prompts across a server-side batching or context boundary |
| `ignore_eos` | Without it the model stops when it stops, and output length is a property of the model rather than of the config |
| Sampling parameters | Greedy and sampled decoding are different work, and tools differ on what they send by default |
| Load model | A fixed-concurrency (closed loop) run and a fixed-rate (open loop) run measure different things |
| Warmup | Compile, cache and autoscale effects land inside the window unless excluded |
| Token counting | Client re-tokenization and server usage disagree, and tools differ in which they report |
| Server configuration | Same server build, same flags, same model, or the comparison is of two servers |

## Output length

Pin it on both sides: a fixed output length plus `ignore_eos`, so every request generates
exactly the requested number of tokens.

In inference-perf, set `server.ignore_eos: true` and a fixed output distribution:

```yaml
server:
  ignore_eos: true
data:
  output_distribution:
    type: fixed
    mean: 1024        # every request asks for exactly this many tokens
    total_count: 1000
```

`type: fixed` emits `mean` for every request. The default is `type: normal` with a nonzero
`std_dev`, so a config that does not say otherwise is sending a distribution, not a length.

## Input length and the range-ratio footgun

`vllm bench serve` controls input length with `--random-range-ratio`, and **the meaning of that
flag was inverted upstream**, so the same value produces opposite workloads depending on the
version under test:

| vLLM version | Default (`0.0`) produces | Fixed lengths need |
| :--- | :--- | :---
| Before v0.8.4 (vllm-project/vllm#16126) | `Uniform[0, len]`, a mean of roughly half the requested length | `--random-range-ratio 1.0` |
| v0.8.4 and later | Fixed lengths | `--random-range-ratio 0.0` (the default) |

Running the older behavior against an inference-perf run with fixed lengths compares a workload
of about half the tokens against the full one. This was the root cause of a reported cross-tool
throughput gap, and it is the fixture the parity harness in #481 is built around. Version
strings printed by a serving container describe the engine, not the vendored benchmark script,
so check the behavior rather than the version when a container is involved.

The same care applies to inference-perf's `data.input_distribution`: pin it with `type: fixed`
when the goal is comparability rather than a realistic mix.

## Warmup and the measurement window

inference-perf has no dedicated warmup phase; every request it sends is measured. Tools that
exclude a warmup set are therefore reporting a different window on the same server, and the
difference is largest exactly where warmup matters most: first-token latency tails on backends
that compile or populate caches on first use.

Until a first-class warmup stage exists, approximate it with a short first stage in
`load.stages` and compare later stages only, or hold the server warm before the run and say so
alongside the numbers.

## Load model

`load.type: constant` or `poisson` offers requests at a rate, independent of how fast the
server answers. `load.type: concurrent` keeps a fixed number of requests in flight, so
throughput is a function of latency by construction. A closed-loop run and an open-loop run are
not comparable at any rate, and neither is a comparison where one tool caps per-worker
concurrency below the other's offered load.

## Which side counted the tokens

Tools differ in whether reported output tokens are the server's own count or the client's
re-tokenization of the response, and the two disagree. See
[Token Accounting and Provenance](./metrics.md#token-accounting-and-provenance) for what each
inference-perf field is derived from. For a cross-tool comparison, prefer the server-reported
count on both sides, and set `report.request_lifecycle.use_server_output_tokens: true` so the
per-token latency metrics are normalized by it.

## Server configuration

Hold the server identical: same build, same model and quantization, same
`--max-model-len`, same batching and cache flags. Note that input length interacts with this:
prompts that are longer on one side, including the tokenizer and chat-template overhead the
client does not model, can cross a chunked-prefill or context boundary and change the server's
batching, which shows up as a client-side latency difference that no client caused.

## Flag and setting map

**Checked on 2026-11-30 against `vllm bench serve` from vLLM v0.34.0 and `aiperf profile` from
AIPerf v0.14.0.** Both tools have changed what these flags mean between releases, so treat a row
as unverified against any other version and re-read the tool's own `--help` before relying on
it. The version of vLLM the parity harness (#481) pins is the one these rows were read from.

| What you are pinning | inference-perf | `vllm bench serve` v0.34.0 | `aiperf profile` v0.14.0 |
| :--- | :--- | :--- | :---
| Evenly spaced arrivals at a rate `r` | `stages[].request_interval: 1/r` (perfectly even) | `--request-rate` with `--burstiness inf` (spaces requests exactly `1/rate` apart; default `--burstiness 1` draws random gaps rescaled to exactly `--num-prompts`/rate, the construction of `load.type: constant`, `stages[].rate`) | `--request-rate` with `--arrival-pattern constant` (perfectly even) |
| Poisson arrivals at a rate `r` | `stages[].request_interval: "Exponential(r)"` (or `load.type: poisson`, `stages[].rate`, deprecated) | no equivalent at v0.34.0: every finite-rate schedule is rescaled to an anchored total, not a Poisson process | `--request-rate` (default `--arrival-pattern poisson`) |
| Fixed requests in flight | `load.type: concurrent`, `stages[].concurrency_level` | `--max-concurrency` | `--concurrency` |
| How much load to send | `stages[].duration`, or `num_requests` under `concurrent` | `--num-prompts` | `--request-count`, or `--benchmark-duration` |
| Input length | `data.input_distribution` (`type: fixed`, `mean`) | `--random-input-len` (or `--input-len`) with `--random-range-ratio 0` | `--isl` with `--isl-stddev 0` |
| Output length | `data.output_distribution` (`type: fixed`, `mean`) | `--random-output-len` (or `--output-len`) with `--random-range-ratio 0` | `--osl` with `--osl-stddev 0` |
| Generate to the length cap | `server.ignore_eos: true` | `--ignore-eos` (always on with `--dataset-name random`) | `--extra-inputs ignore_eos:true` |
| Streaming | `api.streaming` | fixed by the endpoint, no flag | `--streaming` |
| Tokenizer | `tokenizer.pretrained_model_name_or_path` | `--tokenizer` | `--tokenizer` |
| Reproducible prompts | `load.base_seed` (default current time), except `shared_prefix`, which reads `data.shared_prefix.seed` (default unseeded) | `--seed` (default `0`) | `--random-seed` |
| Excluded warmup | no equivalent | `--num-warmups`, `--ready-check-timeout-sec` (both default `0`) | `--warmup-request-count`, `--warmup-duration` |
| Sampling parameters | no equivalent for synthetic data | `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--frequency-penalty`, `--presence-penalty`, `--repetition-penalty` | `--extra-inputs temperature:0` and similar |

### Where the map breaks

These are the rows that cannot be translated by substituting a value, and they are the reason
a converted config still needs reading:

- **Arrival spacing defaults disagree.** AIPerf defaults to Poisson at a given rate
  (`--arrival-pattern poisson`), an unanchored Poisson process: with `--request-count` its total
  time drifts (matching deprecated `load.type: poisson` with workers), and with
  `--benchmark-duration` its window is fixed and request count varies (matching
  `request_interval: "Exponential(40)"` at rate 40 over a fixed `duration`). vLLM v0.34.0 draws
  random gaps and rescales
  them so the last request lands at exactly `--num-prompts / --request-rate` (`get_request` in
  `vllm/benchmarks/serve.py`), which is the construction of `load.type: constant`. Neither is the
  evenly spaced stimulus `request_interval: 0.025` produces, so "rate 40" means a different
  stimulus on each side. Set `--arrival-pattern` explicitly on the AIPerf side or compare only
  average offered rate. vLLM has no unanchored Poisson setting: at v0.34.0 `--burstiness inf`
  spaces requests exactly `1/rate` apart, and other `--burstiness b` values draw gamma intervals
  with shape `b` and scale `1/(b*r)`, which are still rescaled.
- **vLLM sends everything at once unless you ask otherwise.** `--request-rate` defaults to
  `inf`, which also disables `--burstiness`, so the default run offers all `--num-prompts`
  immediately. The nearest inference-perf equivalent is `load.type: concurrent` with
  `concurrency_level` set to the request count, not any rate.
- **Count against duration.** `--num-prompts` and `--request-count` are counts; a `constant`
  inference-perf stage is a rate for a duration, so the count is `rate * duration` and only
  matches when the rate is actually achieved.
- **Special tokens count differently in AIPerf v0.12.0.** vLLM subtracts the tokenizer's special
  tokens before constructing the prompt, and inference-perf counts them inside the input
  length too, so their realized lengths match after the server adds BOS. AIPerf v0.12.0's `--isl`
  counts content tokens; a BOS-prepending server reads one more, so prompts converted at
  v0.12.0 run one token shorter on such servers. AIPerf v0.14.0 subtracts the special tokens
  the way vLLM does, so its `--isl` matches.
- **One range ratio covers both directions by default.** A single `vllm bench serve`
  `--random-range-ratio` value widens input and output together, while inference-perf configures
  each distribution separately. At vLLM v0.34.0 `'{"input": a, "output": b}'` sets the two apart.
  The range is `[floor(len * (1 - r)), ceil(len * (1 + r))]`, the output never drops below 1
  token, and the tool requires `0 <= r < 1`, so the pre-v0.8.4 fixed-length recipe of `1.0` fails
  loudly instead of silently producing a different workload.
- **Nobody's defaults agree.** inference-perf distributions default to `type: normal` with a
  nonzero `std_dev`, AIPerf's `--isl-stddev` and `--osl-stddev` default to `0` (fixed) with
  `--isl` defaulting to 550, and vLLM's range ratio defaults to `0` (fixed) at this version.
  A comparison of two default configs compares three different workloads.
- **Only the peers can exclude a warmup.** AIPerf's warmup requests and vLLM's `--num-warmups`
  are sent and dropped; inference-perf measures everything it sends. See the warmup section above
  for the workaround.
- **Sampling parameters are not configurable here** for synthetic workloads, so runs take the
  server's defaults while both peers can pin greedy decoding. Pin the peer to whatever the
  server defaults to, and say which that was.

### Converting a run automatically

`inference-perf-convert` (#755) turns a `vllm bench serve` or `aiperf profile` argument list into
a config. The peer version is an argument, and only versions whose flag surface was verified
against source convert: `vllm bench serve` (v0.10.0, v0.34.0) and `aiperf profile` (v0.12.0,
v0.14.0) today. Everything after `--` is the peer's own argument list, verbatim.

```bash
inference-perf-convert vllm-bench --peer-version v0.34.0 -o config.yaml -- \
    --model m --dataset-name random --num-prompts 600 --request-rate 40 --ignore-eos
inference-perf-convert aiperf-profile --peer-version v0.14.0 -o config.yaml -- \
    --model m --endpoint-type completions --streaming --osl 64 --concurrency 8 --request-count 48
```

The emitted file starts with a comment block recording the source argv, every assumption made and
every workload-neutral flag dropped. Each break listed above either refuses with a named reason or
is recorded as an assumption (the warmup window, for one); nothing is translated silently. A
refusal exits 2 and writes nothing, so a config that looks converted but changes the workload
cannot come out of it; an argument list the peer itself would reject exits 1. Two AIPerf
defaults refuse on their own: an unset `--osl` (AIPerf then sends no `max_tokens`), and an entry
pool smaller than the converted request count (prompt reuse; AIPerf sizes the pool to an explicit
`--request-count`, so this trips on `--num-dataset-entries` set low, on a `--benchmark-duration`
run past the default pool of 100, or at v0.14.0 on an unbounded `--concurrency` run past 50 where
the default count `2 * concurrency` passes 100). AIPerf's default `chat` endpoint converts to
`api.type: chat`: both tools send each prompt as one user message, so `--isl` sizes the message
content and the server's chat template adds the same tokens on both sides.
`--endpoint-type messages` refuses, since `data.type: random` serves the completions and chat
paths only. A comma-separated
value such as `--concurrency 8,16` is an AIPerf parameter sweep, one run per value, and refuses as
well. Media input flags also refuse: `data.type: random` sends only text and does not read
`data.multimodal`. `--apply-chat-template` refuses because AIPerf compensates synthetic lengths
for template overhead; inference-perf's `data.use_chat_template` instead wraps the completions
prompt on the wire and cannot be combined with `api.type: chat`. With warmup,
AIPerf's phases share a sampler, so entries can repeat after warmup even when the pool covers
the measured request count; warmup prompts carry a prefix.

`--api-key` is never written into the file, which is meant to be checked in, and neither is a
`--header` whose name carries a credential (the `CREDENTIAL_HEADER_FRAGMENTS` rule in
`inference_perf/config/redaction.py`); set `server.api_key` or the header under `api.headers` on
the run host instead. The parity cases in #736 are the converter's acceptance
oracle: converting each case's peer arguments must reproduce its checked-in config.

## Verify before comparing

1. Compare the total tokens each tool sent and received, not just the rates. For fixed lengths,
   totals should equal requests times length on both sides; a total that lands near half the
   expected value is the range-ratio case above.
2. Compare the input and output length statistics each tool prints. Equal means and unequal
   minima and maxima still means non-comparable workloads.
3. Check `token_count_mismatches` and `client_fallback_requests` in the inference-perf report. A
   nonzero value means its own counts are mixed-source, which has to be resolved before
   attributing a delta to the other tool.
4. Only after those agree, compare throughput and latency, and report the configuration of both
   runs alongside the numbers.
