# Load Generation Guide

Inference Perf generates load at the specified request rate based on a multi-process architecture where it uses the CPUs available to the process to spin off as many worker processes as denoted by [`num_workers`](config.md#load-configuration), and within each worker process runs an `asyncio` (`uvloop` on POSIX) event loop bounded by a semaphore of size [`worker_max_concurrency`](config.md#load-configuration) to achieve the specified request rate. By default `num_workers` is `min(CPU affinity, cgroup CPU quota when present, host CPUs)`, so container CPU limits and cpuset/taskset pinning are honored. This multi-process architecture allows inference-perf to scale to 10k+ QPS which is not possible otherwise. Windows uses a `spawn` context because forkserver is unavailable; POSIX uses `forkserver`.

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./images/loadgen-architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./images/loadgen-architecture-light.svg">
  <img alt="Load Generator Multi-Process Architecture" src="./images/loadgen-architecture-light.svg">
</picture>

## Recommended Configuration

Choose the right machine to run inference-perf on. The maximum concurrency you can get from the benchmarking tool and the ability to hit the desired QPS relies on the machine on which you are running on. Especially the number of CPUs / cores and the clock speed help with the concurrency. 

**For rate-based load types (`constant`, deprecated `poisson`):**
Maximum concurrency you can reach is bounded by `num_workers * worker_max_concurrency` unless `worker_max_concurrency: 0` is set to lift the ceiling (open-loop dispatch). You can only have as many in-flight requests. Our recommendation is to not change `num_workers` since it is automatically set by inference-perf to `min(CPU affinity, cgroup CPU quota when present, host CPUs)` and change `worker_max_concurrency` when needed. It is set to `100` by default. But more powerful CPUs can handle up to 1000. Note that a fractional CPU quota (e.g. `limits.cpu: "500m"`) yields `num_workers=1`, which lowers the `num_workers * worker_max_concurrency` ceiling; the resolved value and its source are logged at debug level on startup, and the effective config is printed on startup.

**For concurrent load type (`concurrent`):**
The tool automatically manages worker allocation based on your specified `concurrency_level`. The `worker_max_concurrency` setting is ignored for concurrent load types, as workers are dynamically allocated to achieve the exact concurrency specified. When the data generator pins requests to workers (`shared_prefix` with `enable_multi_turn_chat`, `conversation_replay`), `concurrency_level` is split across only the workers those pins can reach, so a run with a single pinned group still delivers the full `concurrency_level`.

You have the following options to generate load with inference-perf.

### Sweep request rates until saturation

1. Set the sweep option to true in the config file.
2. Choose linear (recommended) or gemoetric progression for request rates.

```yaml
load:
  type: constant  # or 'poisson' - sweep not available for 'concurrent'
  sweep:
    type: linear
```

Regardless of the serving stack, accelerator you are running on or the number of replicas, this will make sure it will generate different request rates until the server is saturated. Saturation detection is done by doing an initial run with a 1000 concurrent requests and identifying the maximum QPS the server can handle by looking at the burn rate. This QPS is then used as the upper bound for the sweep.

### Generate specific QPS

1. Set the desired request rate in the load generation config with the appropriate stages.
2. Choose the right machine as described above and set the `worker_max_concurrency` as appropriate.

This should allow the tool to generate the requested QPS.

```yaml
load:
  type: constant  # rate-based load generation
  stages:
  - rate: 100      # requests per second
    duration: 60   # duration in seconds
  num_workers: 32
  worker_max_concurrency: 250
```

### Generate a specific arrival pattern

Set `request_interval` instead of `rate` to choose how requests are spaced: a number sends them exactly that many seconds apart, and a distribution draws each gap. Either may vary with stage time `t`. `request_interval: "Exponential(r)"` is a Poisson process at `r` requests per second; a gamma gap with shape below 1 sends the same average load in bursts. Works with `load.type: constant` (the default) or with `load.type` omitted, since the gap distribution is the arrival process. See [Request interval](./config.md#request-interval) for the forms accepted.

```yaml
load:
  stages:
  - request_interval: "Exponential(100)"   # 100 per second on average, Poisson spaced
    duration: 60
  num_workers: 32
  worker_max_concurrency: 250
```

### Generate load with fixed concurrency levels

Use the `concurrent` load type when you want to specify exact concurrency levels rather than request rates. This is ideal for testing how your system performs under specific concurrent user loads.

```yaml
load:
  type: concurrent
  stages:
  - num_requests: 1000
    concurrency_level: 32
  - num_requests: 2000
    concurrency_level: 64
```

**Key differences from rate-based load types:**
- Uses `num_requests` and `concurrency_level` instead of `rate` and `duration`
- Maintains exactly the specified concurrency throughout the test
- Cannot be used with sweep configuration
- Workers are dynamically allocated based on concurrency requirements

**Configuration validation:**
- `concurrent` load type requires `num_requests` and `concurrency_level` for each stage, except
  under `data.type: conversation_replay`, where an omitted `concurrency_level` defaults to
  `data.conversation_replay.num_conversations`
- `rate` and `duration` are not allowed and will cause validation errors
- `sweep` configuration is incompatible with concurrent load type

### Benchmark an overloaded server: open loop

By default a worker takes one of its `worker_max_concurrency` permits *before*
it waits for a request's scheduled time and holds it until the request finishes.
Once `num_workers * worker_max_concurrency` requests are outstanding, later
sends go out late: the load becomes closed-loop and the server is offered only
what it can absorb.

With `worker_max_concurrency: 0`, `constant`, `poisson`, and `trace_replay`
requests are sent at their scheduled times however many are in flight. Size the
connection pool for it (`worker_max_tcp_connections: 0` means no limit);
otherwise sends wait for a free connection after they are timestamped, which
shows up as latency rather than as schedule delay.

```yaml
load:
  type: poisson
  stages:
  - rate: 50
    duration: 120
  worker_max_concurrency: 0
  worker_max_tcp_connections: 0
```

Check `load_summary.schedule_delay` (send time minus scheduled time) and
`load_summary.achieved_rate` in each stage report: under open-loop dispatch the
delay stays in the milliseconds and the achieved rate matches the requested one,
however slow the server is.

For unbounded rate-based runs (and affinity-pinning data generators), each
worker owns its own request channel (round-robin sharded across workers). For
stateless lazy data generators (such as `random`, which builds a prompt that
tokenizes to the requested length), each worker builds payloads on a dedicated
thread so a long prompt being built does not hold back a request that is
already due. Building still costs client CPU: a long random prompt takes on the
order of 100 ms of one core, so with long prompts the rate one worker can
sustain is limited, and a rate above `num_workers` times that limit shows up as
a growing schedule delay. Give the load generator enough workers, and cores for
them, for the highest rate in the sweep.

### Ending rate stages at their planned end: hard stop

By default a `constant` or `poisson` stage lasts until every scheduled request
has finished, and `stage_teardown_grace_seconds` applies when a stage ends early
(e.g., on a timeout, circuit breaker, or `stop_condition`/`stop_conditions`).
With `hard_stop: true`, a stage ends at its planned end (`start + duration`, or
`effective_duration` when `stop_condition`/`stop_conditions` is set), or
immediately when a measured `stop_condition`/`stop_conditions` fires early:
nothing more is sent and every request still in flight is cancelled at once with
no teardown grace. Cancelled requests are reported under `cancelled` with error
type `StageTeardownCancelled` (and in `requests.incomplete` of the benchmark
report) and are kept out of latency statistics and the throughput window.

```yaml
load:
  type: poisson
  stages:
  - rate: 50
    duration: 120
  hard_stop: true
```

With `hard_stop`, workers check for the end of a stage at least every 20 ms, so
requests in flight at the end are cancelled within about 20 ms of the deadline.

### Run with specific concurrency instead of QPS (Legacy approach)

**Note: This approach is deprecated. Use the `concurrent` load type instead for better concurrency control.**

You might be interested in only specifying the concurrency (number of users) on the benchmarking side. In this case, modify `num_workers` and `worker_max_concurrency` in such a way that `num_workers * worker_max_concurrency` gives you the desired concurrency number. Then set the QPS really high so as to keep all the workers fully utilized.

For example, if you need to run with concurrency of 32 and you have 4 CPUs on your machine, set the following:
```yaml
load:
  type: constant
  stages:
  - rate: 10000
    duration: 60
  num_workers: 4
  worker_max_concurrency: 8
```

### Reproducible Runs with Base Seed

Each worker process is seeded with a unique random seed derived from a base seed: `(base_seed + worker_id) % 2^32`. This ensures that workers generate distinct random sequences (e.g., for data selection and LoRA adapter assignment) while still allowing reproducible runs.

By default, `base_seed` is set to the current time in milliseconds, so each run produces different random behavior. To make runs reproducible, set `base_seed` to a fixed value:

```yaml
load:
  type: constant
  stages:
  - rate: 100
    duration: 60
  base_seed: 12345    # Fixed seed for reproducible runs
```

This is useful for:
- Comparing performance across different server configurations with identical request patterns
- Debugging issues by replaying the exact same workload
- Ensuring consistent benchmarking results across multiple runs

### MultiLoRA Traffic Splitting

MultiLoRA support enables benchmarking multiple LoRA (Low-Rank Adaptation) adapters simultaneously by distributing traffic across them according to specified weights. This is useful for:
- A/B testing different LoRA adapters
- Simulating multi-tenant inference deployments
- Benchmarking adapter-specific performance characteristics

#### Configuration

Add `lora_traffic_split` to your load configuration to specify adapters and their traffic weights:

```yaml
load:
  type: constant
  stages:
  - rate: 100
    duration: 60
  lora_traffic_split:
    - name: movie       # LoRA adapter name
      split: 0.50       # 50% of traffic
    - name: consumer    # Another adapter
      split: 0.50       # 50% of traffic
```

**Key requirements:**
- The `split` values across all adapters must sum to exactly 1.0
- Each adapter `name` should match the LoRA adapter name configured on your inference server
- Works with all load types: `constant`, `poisson`, `concurrent`, and `trace_replay`

#### How It Works

1. For each request, the load generator randomly selects a LoRA adapter based on the specified probability weights
2. The selected adapter name is sent in the API request's `model` field
3. The inference server (vLLM, SGLang, etc.) routes the request to the appropriate adapter

#### Per-Adapter Reports

Enable per-adapter reporting to analyze performance for each LoRA adapter separately:

```yaml
report:
  request_lifecycle:
    summary: true
    per_stage: true
    per_adapter: true         # Generate metrics grouped by adapter
    per_adapter_stage: true   # Generate metrics grouped by adapter and stage
```

This generates separate report files:
- `adapter_{adapter_name}_lifecycle_metrics` - Overall metrics per adapter
- `adapter_{adapter_name}_stage_{stage_id}_lifecycle_metrics` - Per-adapter metrics for each load stage

#### Example Use Cases

**A/B Testing Adapters:**
```yaml
lora_traffic_split:
  - name: baseline
    split: 0.5
  - name: optimized
    split: 0.5
```

**Multi-Domain Inference:**
```yaml
lora_traffic_split:
  - name: medical
    split: 0.33
  - name: legal
    split: 0.33
  - name: technical
    split: 0.34
```

**Gradual Rollout:**
```yaml
lora_traffic_split:
  - name: stable
    split: 0.9
  - name: experimental
    split: 0.1
```

### Replay traffic from production systems

Trace replay allows you to reproduce real-world production traffic patterns in your benchmarks. This is valuable for testing how your inference server performs under realistic load patterns, including request bursts, idle periods, and varying token distributions.

Two trace formats are supported: [AzurePublicDataset](https://github.com/Azure/AzurePublicDataset/blob/master/data/AzureLLMInferenceTrace_conv.csv), timestamped request logs with input and output token counts, and [Mooncake](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release), which also records the prefix blocks requests share (see [Mooncake Traces](#mooncake-traces)).

#### How Trace Replay Works

Trace replay operates on two dimensions:

1. **Request Timing**: Controls *when* requests are sent by replaying the original timing pattern from the trace
2. **Request Sizing**: Controls the number of input/output tokens in each request

#### Configuration

To replay both timing and token counts from a trace file, you need to configure both the load and data sections:

**Load Configuration** - Replays the request timing pattern:
```yaml
load:
  type: trace_replay
  trace:
    file: ./traces/traces.csv
    format: AzurePublicDataset
```

**Data Configuration** - Trace replay feature is only supported for random data generator. Matches the token counts from the trace:
```yaml
data:
  type: random
  trace:
    file: ./traces/traces.csv
    format: AzurePublicDataset
```

#### Trace Format

The AzurePublicDataset format is a CSV file with the following columns:
```
TIMESTAMP, ContextTokens, GeneratedTokens
```

For example:
```
2023-01-01 00:00:00.000, 150, 200
2023-01-01 00:00:05.500, 300, 150
```

The trace reader normalizes timestamps to start from 0, so only the relative timing between requests matters.

#### Mooncake Traces

Mooncake's FAST'25 traces hold one JSON object per line, in a `.jsonl` file or compressed as `.jsonl.gz` or `.jsonl.zst`:

```json
{"timestamp": 27482, "input_length": 6955, "output_length": 52, "hash_ids": [46, 47, 48]}
```

`timestamp` is the arrival time in milliseconds and the lengths are token counts. `hash_ids` are the ids of the prompt's blocks of `block_size` tokens (512 in Mooncake's traces), numbered across the whole trace: requests with equal leading ids share that prefix. A line with a missing field, a boolean or negative count, an `output_length` of 0 (it is sent as `max_tokens`, where 0 means the client's default of 30), a hash id that is not an integer, or more hash ids than `ceil(input_length / block_size)` fails the load, naming the line.

Name the format on both sides, as for AzurePublicDataset. `block_size` goes under `data.trace` only: `load.trace` takes just the send times.

<!-- checked-example -->
```yaml
load:
  type: trace_replay
  trace:
    file: ./traces/conversation_trace.jsonl
    format: Mooncake
```

<!-- checked-example -->
```yaml
data:
  type: random
  trace:
    file: ./traces/conversation_trace.jsonl
    format: Mooncake
    block_size: 512
```

Under `trace_replay` the earliest timestamp is sent at t = 0 and every request at its offset from it. With `data.trace` alone, a `constant` or `poisson` stage sends each row once, in file order; a `constant` stage needs `rate * duration` of at least the number of rows.

A Mooncake trace records no text, so the prompts are built from `data.corpus_file_path`, by default the Shakespeare text in `inference_perf/assets`:

- Each hash id is a fixed run of `block_size` tokens, picked from `load.base_seed` and the id alone, so requests with equal leading hash ids send equal leading tokens, from any worker.
- Blocks start and end on word boundaries, so the tokenizer does not merge tokens across them. The first block is shorter by the special tokens the tokenizer adds (a BOS), so block k is prompt tokens `[k * block_size, (k + 1) * block_size)`.
- Tokens past the named blocks are picked from `load.base_seed` and the line, so they differ between requests.
- The prompt, or the chat user message, tokenizes to `input_length`, counted with the BOS as `data.type: random` counts it, and `max_tokens` is `output_length`.

The same `load.base_seed` sends the same prompts, so a second run against a server that keeps its prefix cache starts warm. Change the seed or restart the server between runs.

## Troubleshooting

You can observe how accurate the tool is generating your desired load by looking at few things:

1. You can look at the config printed by inference-perf on startup to see what values were set for concurrency.

```
load:
  type: constant
  interval: 1.0
  stages:
  - rate: 1.0
    duration: 30
  sweep: null
  num_workers: 8
  worker_max_concurrency: 100
  worker_max_tcp_connections: 2500
```

2. You can look at the report to find the request rate (qps) achieved by the tool in sending the requests and the scheduling delay of how long the once queued a request had to wait. Ideally scheduling delay should be low (median delay should be less than 10 milliseconds) and the achieved rate should be very close to the specified rate for a fully accurate run.

```
  "load_summary": {
    "count": 30,
    "schedule_delay": {
      "mean": 0.0013255793989325564,
      "min": -0.00017004436813294888,
      "p0.1": -0.0001657977499999106,
      "p1": -0.00012757818680256605,
      "p5": -9.93020366877317e-06,
      "p10": 0.00017018378712236888,
      "p25": 0.000747388694435358,
      "median": 0.001130684744566679,
      "p75": 0.0018416460952721536,
      "p90": 0.0025742141995579006,
      "p95": 0.0027860384550876917,
      "p99": 0.0039429504936561,
      "p99.9": 0.004365706989075994,
      "max": 0.004412679933011532
    },
    "send_duration": 29.60411316808313,
    "requested_rate": 1.0,
    "achieved_rate": 0.9795936069878817
  },
```

If you notice issues with the delay or achieved rate, that means the benchmarking machine or the concurrency parameters need to be tweaked further.