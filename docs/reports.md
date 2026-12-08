# Inference Perf Reports

`inference-perf` generates detailed reports in JSON format after a benchmark run. These reports help you analyze the performance in depth.

## Report Files

By default, reports are saved in a directory named `reports-YYYYMMDD-HHMMSS/`. The following files are typically generated:

- **`summary_lifecycle_metrics.json`**: Aggregated metrics for the entire benchmark run.
- **`stage_N_lifecycle_metrics.json`**: Metrics for a specific load stage (where N is the stage index).
- **`per_request_lifecycle_metrics.json`**: Raw data for every single request, including timestamps and token counts.
- **`config.yaml`**: A copy of the configuration used for the run, with credentials redacted (see [Credentials](config.md#credentials)).

For Weka replay runs with `separate_subagent_session_ids` enabled, each per-request
entry keeps `session_id` as the enclosing replay session used for aggregation and
adds `request_session_id` for the wire identity sent through
`api.session_id_header_key`. Parent requests omit `request_session_id` because their
wire identity is already the enclosing `session_id`.

A request that carried a per-request SLO (see [Goodput](goodput.md#2-per-request-via-headers))
has `ttft_slo_sec`, `tpot_slo_sec` or `request_latency_slo_sec` at the top level of its
per-request entry, in seconds. They are written whatever `per_request_fields` is set to, and for
failed and cancelled requests too, so goodput can be recomputed from this file, as
[grouping by request label](analysis.md#grouping-by-request-label) does.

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
        "p90": 5.94
      },
      "time_to_first_token": {
        "mean": 0.80,
        "median": 0.20,
        "p90": 2.26
      },
      "time_to_first_output_token": {
        "mean": 0.80,
        "median": 0.20,
        "p90": 2.26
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
- **`successes`**: Metrics for successful requests. Three fields describe whether those requests ran to the output length they asked for:
  - `finish_reasons`: how many successful requests ended with each reason the server reported, verbatim (OpenAI `finish_reason`: `stop`, `length`, `tool_calls`, ...; Anthropic `stop_reason`: `end_turn`, `max_tokens`, ...; SGLang `/generate` `meta_info.finish_reason.type`; Ollama `done_reason`). `length` and `max_tokens` mean the requested budget was reached; anything else means the server halted on its own. Requests whose server reported no reason are not counted.
  - `output_shortfalls`: how many successful requests delivered fewer output tokens than their requested `max_tokens` (using server-reported `usage.completion_tokens` / `usage.output_tokens` when present, else the client-side count). Short HTTP 200 completions stay in `successes` so measured throughput and latency reflect what the server actually generated.
  - `ignore_eos_shortfalls`: how many of those shortfalls came from requests whose wire payload carried `ignore_eos: true` (Anthropic and Ollama requests never send `ignore_eos`, and replay turns that override `ignore_eos: false` per request are excluded). When this count is non-zero, `validation.json` emits a `summary.output_shortfalls` (and per-stage `per_stage.output_shortfalls`) warning and logs it, flagging that the server stopped early, ignored `ignore_eos`, or hit a context cap. Each per-request entry also records `max_tokens` and `ignore_eos` when carried by the request body, alongside `info.response_metrics.finish_reason`.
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
lifecycle reports, where a session is a graph of dependent requests. Alongside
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

## Prometheus time-series export

With a Prometheus metrics client configured, enable `report.prometheus.raw_time_series`
to write `server_prometheus_time_series.json` alongside any summary or stage reports.
It contains the engine's declared series across the run, including each replica's
labels, Unix evaluation timestamps in seconds, and Prometheus sample strings without
rounding. Use `raw_time_series_interval` to set the step in seconds (the default is
the configured scrape interval). Prometheus applies its normal range-query lookback
and point limits; increase the step for long runs if the server rejects the query.

To also write `runner_prometheus_time_series.json`, enable the runner's
`observability.metrics` endpoint, configure Prometheus to scrape it, and identify
this runner's target with `runtime_metric_filters`. Use matchers that uniquely select
the benchmark runner, not a shared job with several concurrent runs.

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

An empty query writes `[]`; a failed query does not write that source's artifact.
BR v0.2 stage partials include supported server series when exactly one stream
matches a field and has samples in that stage. Ambiguous or unmapped streams stay
in the raw artifact. The server component links to that artifact when the output
backends share the same filename prefix.
