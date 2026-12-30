# Inference Perf Reports

`inference-perf` generates detailed reports in JSON format as a benchmark runs. These reports help you analyze the performance in depth.

## Report Files

By default, reports are saved in a directory named `reports-YYYYMMDD-HHMMSS/`. The following files are typically generated:

- **`summary_lifecycle_metrics.json`**: Aggregated metrics for the entire benchmark run.
- **`stage_N_lifecycle_metrics.json`**: Metrics for a specific load stage (where N is the stage index).
  A stage that a stop condition, its duration or an abnormal end ended starts this file with `stop_reason`, the same reason `inference_perf_stage_stops_total` counts it under: the name of the `stop_conditions` entry that held, `stop_condition` for a single `stop_condition`, `duration`, or `failed`, `timed_out` or `interrupted`. When a stop condition held, `met_at` (the stage second it held at) and `values_when_met` (the value of each term it read, or `null` when a term has no reading yet) follow it. See [stop conditions](config.md#stop-conditions).
- **`per_request_lifecycle_metrics.json`**: Raw data for every single request, including timestamps and token counts.
- **`config.yaml`**: A copy of the configuration used for the run, with credentials redacted (see [Credentials](config.md#credentials)).

For Weka replay runs with `separate_subagent_session_ids` enabled, each per-request
entry keeps `session_id` as the enclosing replay session used for aggregation and
adds `request_session_id` for the wire identity sent through
`api.session_id_header_key`. Parent requests omit `request_session_id` because their
wire identity is already the enclosing `session_id`.

Each entry from a model server (any `server.type` but `mock`) also carries `request_id`,
the ID sent through `api.request_id_header_key` (`x-request-id` by default), so the entry
can be matched to the logs of a server that records that header, even for a request that
timed out after it was sent. An ID already set under that header through `api.headers` or
the data's own headers (OTel trace replay's `attribute_to_header_map` or
`load.traffic_classes[].headers`) is sent as is and reported without surrounding
whitespace. A traffic class that sets it, or an OTel span missing the mapped attribute
(whose value is then `default`), gives all those requests the same ID. An empty one in the
data's headers is replaced by a generated ID. With an empty `api.request_id_header_key`,
no `request_id` is generated or reported; `server_request_id` still is. The key may not
name a credential, session or SLO header, or an empty `api.headers` entry; named
`x-request-id`, it turns off for a session or SLO header or an empty entry instead, so a
config written before it existed still loads. Name a header used for nothing else: under
another one, such as `Content-Type`, the ID is sent as that header when the request does
not set it, and that header's value is reported as the ID when it does.

Entries also carry `server_request_id`, the ID the server reported, which matters most for
servers that ignore that header: the response body's `id` (from the first streamed event
that has one; at the top level, or in `message`, `meta_info` or `response`, where
Anthropic's `message_start` event, SGLang's `/generate` and the Responses API's stream
events carry it; a field named `request_id` is not read), else the `x-request-id` response
header. With `api.session_id_header_key` set to `x-request-id`, that response header is
never read (the body's `id` and the `async_polling` job ID still are; a server that builds
its `id` from `x-request-id` then gives every request of a session the same one); with
`api.session_token_header_key` set to it, no entry carries `server_request_id`, so a token
cannot reach the report through it. With `api.async_polling`, the body is the final
poll's, and the job ID from the `202` body (`async_polling.id_json_field`) stands in,
ahead of the response header, when that body has no `id` or no poll returned a final
result (polling timed out, was cancelled or hit a connection error). Entries omit it when
no ID can be read, including when no response came back.

A request that carried a per-request SLO (see [Goodput](goodput.md#2-per-request-via-headers))
has `ttft_slo_sec`, `tpot_slo_sec` or `request_latency_slo_sec` at the top level of its
per-request entry, in seconds. They are written whatever `per_request_fields` is set to, and for
failed and cancelled requests too, so goodput can be recomputed from this file, as
[grouping by request label](analysis.md#grouping-by-request-label) does.

### When reports are written

Each stage's own reports are written as soon as the stage ends, before the next stage starts: the enabled ones among `stage_N_lifecycle_metrics.json`, `adapter_<name>_stage_N_lifecycle_metrics.json` and `stage_N_session_lifecycle_metrics.json`, the BR0.2 partial `inference-perf.partial.stage_N.yaml` (see [BR0.2](br_v0_2.md)) unless `report.prometheus.per_stage` or `report.prometheus.raw_time_series` is on, and `config.yaml`. A [warmup stage](config.md#warmup-stages) has no reports, so nothing is written when it ends. If the run dies later, for example because it is OOM-killed, the reports of the stages it completed are kept.

Reports that cover the whole run are written once, at the end: the summaries, the per-request, per-session and per-adapter reports, the Prometheus reports (including the per-stage ones and the [time-series export](#prometheus-time-series-export), which are queried after the scrape that covers the end of the stage, and with them the BR0.2 partials, which then carry each stage's server metrics), the [batch reports](#batch-reports) (including `stage_N_batch_lifecycle_metrics.json`) and `validation.json`. The end-of-run pass writes the stage reports again, with the same contents; Google Cloud Storage and S3 keep the copy written when the stage ended, since they skip files that already exist. If some of a stage's metrics have still not reached the main process 10 seconds after the last one arrived (a warning is logged), that stage's reports are written only at the end.

The stage-end write happens while no load is in flight, alongside the `load.interval` pause between stages, so it only lengthens that pause when it takes longer.

## Understanding the Report Structure

Here is an example snippet from a `summary_lifecycle_metrics.json` report:

```json
{
  "successes": {
    "count": 480,
    "latency": {
      "request_latency": {
        "mean": 3.31,
        "median": 2.11,
        "p90": 5.94,
        "count": 480
      },
      "time_to_first_token": {
        "mean": 0.80,
        "median": 0.20,
        "p90": 2.26,
        "count": 480
      },
      "time_to_first_output_token": {
        "mean": 0.80,
        "median": 0.20,
        "p90": 2.26,
        "count": 480
      }
    },
    "throughput": {
      "requests_per_sec": 1.02,
      "total_tokens_per_sec": 676.12
    },
    "finish_reasons": {
      "length": 478,
      "stop": 2
    },
    "output_shortfalls": 2,
    "ignore_eos_shortfalls": 0
  },
  "failures": {
    "count": 3,
    "request_latency": {
      "mean": 9.948665728999458,
      "min": 0.5831485409980814,
      "p90": 11.684405915999378
    },
    "prompt_tokens": {
      "total": 0.0,
      "cached": 0.0,
      "uncached": 0.0,
      "mean": 0.0,
      "min": 0.0,
      "p90": 0.0,
    },
    "by_label": {
      "504 - Gateway Timeout": {
        "count": 2,
        "messages": [
          {
            "message": "...504 Gateway Time-out...",
            "session_ids": [
              "trace1715_066de3655406_a9687407",
              "trace2210_1f9b0c4d7e21_b3c58120"
            ]
          }
        ]
      },
      "400 - Invalid JSON": {
        "count": 1,
        "messages": [
          {
            "message": "...Invalid JSON: EOF while parsing a string at line 202 column 31...",
            "session_ids": [
              "trace42_9f000393d262_f395c930"
            ]
          }
        ]
      }
    }
  }
}
```

*(Note: Actual reports contain more percentiles and metrics).*

### Key Sections

- **`load_summary`**: Details about the requested vs achieved load.
- **`successes`**: Metrics for successful requests. Each `latency` distribution carries `count`, the number of samples it summarizes. The counts differ: `time_to_first_token` counts the streamed requests, `time_per_output_token` the streamed requests with more than one output token, and `inter_token_latency` the gaps between tokens, so `successes.count` is not the sample size behind every percentile. Three fields describe whether those requests ran to the output length they asked for:
  - `finish_reasons`: how many successful requests ended with each reason the server reported, verbatim (OpenAI `finish_reason`: `stop`, `length`, `tool_calls`, ...; Anthropic `stop_reason`: `end_turn`, `max_tokens`, ...; SGLang `/generate` `meta_info.finish_reason.type`; Ollama `done_reason`; TGI `/generate` `details.finish_reason`: `length`, `eos_token`, `stop_sequence`; Responses `status`, or `incomplete_details.reason` for an incomplete response). `length`, `max_tokens` and `max_output_tokens` mean the requested budget was reached; anything else means the server halted on its own. Requests whose server reported no reason are not counted.
  - `output_shortfalls`: how many successful requests delivered fewer output tokens than their requested `max_tokens` (using server-reported `usage.completion_tokens` / `usage.output_tokens` when present, else the client-side count). Short HTTP 200 completions stay in `successes` so measured throughput and latency reflect what the server actually generated.
  - `ignore_eos_shortfalls`: how many of those shortfalls came from requests whose wire payload carried `ignore_eos: true` (Anthropic, Ollama and TGI `/generate` requests never send `ignore_eos`, and replay turns that override `ignore_eos: false` per request are excluded). When this count is non-zero, `validation.json` emits a `summary.output_shortfalls` (and per-stage `per_stage.output_shortfalls`) warning and logs it, flagging that the server stopped early, ignored `ignore_eos`, or hit a context cap. Each per-request entry also records `max_tokens` and `ignore_eos` when carried by the request body, alongside `info.response_metrics.finish_reason`.
- **`failures`**: Metrics for failed requests, including the per-label error breakdown. A request fails on a non-200 status, on a transport error, or on a 200 whose body is not a completion: a body or stream frame carrying a top-level `error` (label `inbanderror`, `error_msg` is the JSON of that body or frame), a unary body whose `choices` or `usage` is not shaped like a completion's (label `validationerror`, for example a choice with no `message` or `text`), or one with neither completion content nor `usage` (label `emptyresponseerror`). The body is kept as `response` in the per-request report in every case.

  The `by_label` keys and the `error_type` label on the runtime counter
  `inference_perf_requests_total` ([runtime_metrics.md](./runtime_metrics.md)) start from
  the same string on each failed request: the client's exception class, or `HTTP Error <status>`.
  The counter exports that string unchanged. The report shortens it: an HTTP error becomes
  `<code> - <label>`, with the label taken from the status code, else from patterns in the
  message text, else `other`. A non-HTTP error becomes a short label matched from the message,
  else the lowercased exception class. So `HTTP Error 504` on the endpoint is
  `504 - Gateway Timeout` here, and the per-stage counts agree once the labels are mapped.
- **`cancelled`**: (Only when present) Requests still in flight when the stage's teardown grace
  ran out. Neither successes nor failures, and excluded from the throughput window: `count`,
  `in_flight_sec` (how long each had been waiting, a lower bound on its latency) and
  `prompt_tokens`. The llm-d benchmark report partial counts them under `requests.incomplete`, not
  `requests.failures`. See
  [`stage_teardown_grace_seconds`](./otel_trace_replay.md#stage-timing-max_stage_duration-and-stage_teardown_grace_seconds).
- **`goodput_metrics`**: (Optional) Goodput statistics if constraints were configured.

### Token Counts

`successes` carries both a client-side and a server-side token count, and they are not
interchangeable: `output_len` is the client's re-tokenization of text, reasoning, tool names, and tool arguments,
`output_tokens` is the server's own count, `prompt_tokens` is the server's count of the prompt
with client tokenization as the fallback, and `token_count_mismatches` counts non-tool requests
where the per-chunk client timeline count disagrees with server output usage. Alongside it, `client_fallback_requests` says how many
requests had no server number at all, per side. See
[Token Accounting and Provenance](./metrics.md#token-accounting-and-provenance) for what each
field is derived from and which one normalizes per-token latency.

Per-request entries in `per_request_lifecycle_metrics.json` use the same names when
`computed_metrics` is on: `output_tokens` is the server count with the client count as the
fallback, `output_len` is the client count alone, and `tpot_output_tokens` is the selected count N
for that request. Measurable TPOT divides by N - 1; NTPOT divides by N. These counts are integers,
or `null` when response metrics are absent.

## Session Reports

Session replay runs (for example OTel trace replay) additionally produce session
lifecycle reports, where a session is a graph of dependent requests. Per-stage session
reports (`stage_N_session_lifecycle_metrics.json`) carry `stop_reason` (and `met_at`
and `values_when_met` when a stop condition held) in `stage_metadata`. Alongside
`num_sessions_succeeded` and `num_sessions_failed`, the summary carries a
`failures` section with the same shape as the request-level one:

```json
{
  "num_sessions": 100,
  "num_sessions_succeeded": 94,
  "num_sessions_failed": 6,
  "failures": {
    "count": 6,
    "by_label": {
      "predecessor_failed": {
        "count": 4,
        "messages": [
          {
            "message": "predecessor failed",
            "session_ids": ["trace1715_066de3655406", "trace2210_1f9b0c4d7e21"]
          }
        ]
      },
      "recorded_fallback_malformed": {
        "count": 2,
        "messages": [
          {
            "message": "recorded fallback for evt_7 is also malformed",
            "session_ids": ["trace42_9f000393d262"]
          }
        ]
      }
    }
  }
}
```

Unlike request failures, which are bucketed by parsing server error text, session
failures are bucketed on a stable cause code emitted by the replay runtime. The
prose in `messages` may embed per-event ids, so the code is what keeps a cause
from splitting into one bucket per failure.

| Cause code | Meaning |
| --- | --- |
| `predecessor_failed` | An event this one awaited failed, so the request was skipped. |
| `predecessor_wait_failed` | Waiting on a predecessor event timed out. |
| `session_already_failed` | The session was already failed when this event was reached. |
| `recorded_fallback_malformed` | `bad_tool_call_handling=use_recorded` or `truncated_output_handling=use_recorded` fired, but the recorded fallback message was malformed. |
| `substitution_tool_call_expected` | The recorded trace expected a tool call at this slot but the live model returned plain text. |
| `truncated_output` | `truncated_output_handling=fail` fired: the live turn stopped for length without the recorded shape (no text, or no tool call). |
| `request_failed` | The request to the model server raised; `message` carries the exception type and text. |
| `unknown` | The session failed without a more specific cause being recorded. |
| `unreported` | The session was counted as failed but carried no error at all. Should not occur; treat as a bug. |

Tool turns use a separate `tool_token_count_mismatches` counter with a 25% relative
tolerance. See [tool-call output accounting](metrics.md#tool-call-output-accounting)
for the counting, timing, and server-usage contract.

## Batch Reports

A [batch run](config.md#batch-load) (`load.type: batch`) writes these reports instead of the request ones. The
Batch API says when a batch was done, not when each of its lines was, so they have no request latencies.

- **`summary_batch_lifecycle_metrics.json`**: All the run's batches together.
- **`stage_N_batch_lifecycle_metrics.json`**: The same for the batches of one stage, after a `stage_metadata` block
  with the stage's status, wall-clock duration, and `stop_reason` when the stage failed or was interrupted.
- **`per_batch_lifecycle_metrics.json`**: One entry per batch.

`report.batch_lifecycle.summary`, `.per_stage` and `.per_batch` turn each of them off. Like the batch load type, these
reports are experimental: their fields may change.

An entry of `per_batch_lifecycle_metrics.json`, with the batch object cut short:

```json
{
  "stage_id": 0,
  "batch_index": 0,
  "status": "completed",
  "error": null,
  "completion_window": "30m",
  "completion_window_met": true,
  "makespan_sec": 412.0,
  "end_to_end_sec": 418.3,
  "queue_sec": 2.0,
  "run_sec": 405.0,
  "finalize_sec": 5.0,
  "lines": {"total": 1000, "succeeded": 998, "failed": 2, "unanswered": 0},
  "tokens": {"input": 255488, "output": 127744, "lines_without_usage": 0},
  "line_failures": {
    "500 - Internal Server Error": {"count": 2, "messages": [{"message": "worker died"}]}
  },
  "batch": {"id": "batch_68f1", "status": "completed", "created_at": 1765400000, "completed_at": 1765400412}
}
```

- `status`: The status the batch was last seen in. `not_created` means the run was stopped before it created the
  batch, and `error` that a Batch API call failed, with its `error_type` and `error_msg` in `error`. A batch can be
  `completed` with every line failed, so read it, and the times below, next to `lines`.
- `makespan_sec`: From the batch's creation to its completion, by the server's timestamps, which are whole seconds.
  `queue_sec` (to `in_progress_at`), `run_sec` (to `finalizing_at`) and `finalize_sec` (to `completed_at`) are its
  phases.
- `end_to_end_sec`: From the start of the upload to the end of the last download, on the client's clock. It also
  holds the wait of up to `poll_interval_sec` until a poll sees the batch completed.
- `completion_window_met`: Whether the makespan fit in the window. It is `false` for a batch that failed, expired or
  was cancelled.
- `lines`: What became of the input lines: answered with status 200, answered with anything else, or not answered.
- `tokens`: The server's token counts, added up over the lines that succeeded. `lines_without_usage` says how many of
  those lines came back without any.
- `line_failures`: How many lines failed for each reason, labelled as the request reports label theirs. A batch that
  failed as a whole says why in its `error` or in the `errors` of its `batch`.
- `batch`: The fields of the server's batch object that inference-perf reads, as it last sent them. It is `null` for a
  batch whose `status` is `error` or `not_created`; the log has the id of a batch that was created.

A value that is not known is `null`. A batch that did not complete has no `makespan_sec`, `finalize_sec` or
`end_to_end_sec`, and a phase is also `null` when the server left out one of its timestamps.

The summary and the stage reports give the `lines`, `tokens` and `line_failures` of their batches added up, and:

- `benchmark_time_seconds`: The wall-clock time of the stages, added up without the wait between them. It includes the
  uploads, the downloads, and the wait of up to `poll_interval_sec` until a poll sees a batch done.
- `num_batches` and `batches_by_status`: How many batches there were, and how many in each `status`.
- `completion_windows`: How many batches met their window, how many missed it, and for how many that is unknown.
- `makespan_sec`, `end_to_end_sec`, `queue_sec`, `run_sec` and `finalize_sec`: Their distributions, each over the
  batches that have that time.
- `throughput`: The tokens, and the lines that succeeded, per second of `benchmark_time_seconds`.

The distributions have the percentiles of `report.request_lifecycle.percentiles`, and `line_failures` keeps up to
`report.request_lifecycle.max_error_messages` messages per label, as the request reports do.

## Prometheus time-series export

With a Prometheus metrics client configured, enable `report.prometheus.raw_time_series`
to write `server_prometheus_time_series.json` alongside any summary or stage reports.
It holds one entry per labeled stream the engine declares: the metric labels, the Unix
evaluation timestamps in seconds, and Prometheus sample strings, unrounded. Use
`raw_time_series_interval` to set the range-query step in seconds; it defaults to the
configured scrape interval. Prometheus applies its usual lookback and point limits, so
raise the step for a long run if the server rejects the query. Queries are sent with
HTTP POST to avoid server and proxy URL limits. Both sources use the same query
window, which extends beyond the load window. Prometheus evaluates at fixed steps
from the start, so a scrape after the last evaluation point is not captured even
if it falls within the query window. A smaller step reduces this uncaptured tail.

To also write `runner_prometheus_time_series.json`, start the runner's
`observability.metrics` endpoint, have Prometheus scrape it, and identify this runner's
target with `runtime_metric_filters`. Use matchers that pick out one runner: a shared
job name with several concurrent runs mixes their streams. Without
`runtime_metric_filters`, only the model-server series are exported.

```yaml
observability:
  metrics:
    port: 9464
report:
  prometheus:
    raw_time_series: true
    raw_time_series_interval: 15
    runtime_metric_filters:
      - 'job="inference-perf"'
      - 'instance="bench-runner:9464"'
```

Classic histograms are exported through their `_bucket`, `_count` and `_sum` series;
native histograms are not collected. The runner export can also include `*_created`
series for histograms and counters. A successful query with no matches writes `[]`.
A failed query writes no artifact for that source and logs the HTTP status and
Prometheus' own error text, so a rejected query is never reported as a measured zero.

`raw_time_series_interval` and `runtime_metric_filters` are only read when
`raw_time_series` is on. They stay accepted otherwise, so a config file can keep them
while a CLI flag such as `--report.prometheus.raw_time_series false` turns the export
off for one run. The configuration logs a warning that the settings have no effect.

Each BR v0.2 stage partial includes the server series that map to a
`results.observability.components[].time_series` field and have samples inside that
stage's window. A field is filled only when exactly one stream matches it and that
stream has samples in the stage, so the partial never presents one replica's value as
the stage's. Ambiguous streams and unmapped fields stay in the raw artifact, which the
component links to through `raw_data_path` when all output backends share one filename
prefix. The link is relative to the storage `path`, so a prefix such as `sub/` is part
of the link, even if the stage partial is itself written under `sub/`.
