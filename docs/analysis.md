# Analyzing Benchmark Results

`inference-perf` provides a powerful analysis tool to visualize benchmark results across multiple stages or runs. This helps you understand system behavior under load and find optimal operating points.

## Generating Charts

To generate analysis charts, use the `--analyze` flag followed by the path to the directory containing your JSON reports:

```bash
inference-perf --analyze <path-to-reports-dir>
```

This command reads the `stage_N_lifecycle_metrics.json` files that the latest run listed in `validation.json`, the manifest every run writes beside its reports, and generates a set of PNG charts. A fixed report path that is reused by a run with fewer stages keeps the older stage files; they are not in the manifest, so they are skipped with a warning. A directory without a usable `validation.json`, such as one written before v0.7.0, falls back to reading every stage file in it.

The command exits with status 1 if it stops before finishing the charts: `matplotlib` is not installed (install it with `pip install .[analysis]`), or a report directory has no stage lifecycle metrics files. The log says which. With [`--analyze-group-by-labels`](#grouping-by-request-label) it exits with status 0 in these cases, since the grouping needs neither `matplotlib` nor the per-stage reports. An option that is not valid, such as an `--analyze-rate` other than `achieved` or `requested`, exits with status 2.

## Comparing Runs

To plot several runs on the same charts, give more than one report directory and an existing output directory with `-u`:

```bash
inference-perf --analyze runs/vllm runs/sglang -u comparison/
```

The unified charts go into `comparison/`, together with `analyzed_reports_legend.json`, which maps each legend name to its report directory.

Each subplot of a unified chart is one metric. A run that has no value for a metric is left out of that subplot only: a run with `api.streaming: false` has no TTFT and no ITL, so it has a line on the normalized time per output token subplot and none on the other two.

## Chart Options

| Flag | Default | What it does |
| --- | --- | --- |
| `--analyze-labels` | `Report 1`, `Report 2`, ... | Names for the report directories in the unified chart legends. Give one name for each directory, in the same order as `--analyze`. |
| `--analyze-rate` | `achieved` | The rate on the QPS axis. `achieved` is the rate at which requests were sent (`load_summary.achieved_rate`). `requested` is the rate configured for the stage (`load_summary.requested_rate`). The axis label names the rate it shows. |
| `--analyze-latency-stat` | `mean` | The latency statistic to plot: `mean`, `median`, `min`, `max` or a percentile such as `p90`. `p50` is the median. A report has only the percentiles in `report.request_lifecycle.percentiles` of its run. If a stage does not have the statistic, its latency points are skipped with a warning. If a report directory has no stage with the statistic, the unified latency and throughput-vs-latency charts are not drawn for any directory. |

For example, to plot p90 latency against the configured rate, with a name for each run in the legend:

```bash
inference-perf --analyze runs/vllm runs/sglang -u comparison/ \
  --analyze-labels vLLM SGLang --analyze-rate requested --analyze-latency-stat p90
```

The same options are available from Python:

```python
from inference_perf.analysis import analyze_reports

analyze_reports(
    ["runs/vllm", "runs/sglang"],
    "comparison/",
    labels=["vLLM", "SGLang"],
    rate="requested",
    latency_stat="p90",
)
```

## Grouping by Request Label

`--analyze-group-by-labels` summarizes a finished run for each combination of request label values. Requests get labels from OTel trace replay, where `data.otel_trace_replay.attribute_to_label_map` copies span attributes into labels, see [Headers and Labels from Span Attributes](otel_trace_replay.md#headers-and-labels-from-span-attributes).

```bash
inference-perf --analyze runs/multi-tenant --analyze-group-by-labels tenant tenant,priority
```

Each value is one grouping of comma-separated labels. A grouping given twice is summarized once. The command above summarizes the run per `tenant` and per `tenant` and `priority` pair. For each report directory it:

- prints a "Summary by Request Labels" table for each grouping, with its 15 groups that have the most requests. The TTFT P90 column needs 90 in the run's `percentiles`.
- writes `label_slices.json` into the report directory. It is a list with one entry for each group. An entry has the structure of `summary_lifecycle_metrics.json`, computed over the requests in that group, plus a `labels` object with the group's label values.

The grouping reads `per_request_lifecycle_metrics.json`, so the run must have `report.request_lifecycle.per_request: true`.

- `per_request_fields.info` must stay on. It holds the labels and the token counts.
- With `per_request_fields.request: false` the request size is reported as `null`.
- With `per_request_fields.response: false` the response size is reported as `null`, except for embeddings, whose entries carry `response_size_bytes`.
- With `per_request_fields.response_chunks: false` the time to first output token can be later than the run reported, for a streamed response whose reasoning chunks also carry tool call output. The other metrics are not affected.
- Percentiles, goodput constraints, `use_server_output_tokens` and `max_error_messages` are read from the `config.yaml` in the report directory. If it is missing, the defaults are used.
- A request with no value for a listed label is counted under the value `default`. If no request in the run has the label, the command stops with an error that lists the labels the run has.
- Rates such as requests per second are computed over the time from a group's first request start to its last request end, as they are in the per-adapter reports. A group that was active for part of the run is not measured against the whole run.
- Token times are used as the run wrote them. Nothing is tokenized again, so only responses that returned token ids are compared with the server's token count. A group with a streamed response that returned no token ids reports `token_count_mismatches` as `null` where it would report 0, since that response was not checked. A response the server sent no token count for does not count here: the run could not check it either. A count above 0 is kept. `tool_token_count_mismatches` does the same for responses with tool calls.
- Runs made before `scheduled_time` was written on each per-request entry report a schedule delay of 0.
- Goodput from per-request SLO headers needs the SLO of every request. Runs made before these were written on each per-request entry only have them for successful requests, and only with `per_request_fields.computed_metrics: true`.

The charts are drawn as usual after the grouping. The grouping does not need `matplotlib`.

## Available Charts

Here are the charts generated by running analysis on a recent benchmark run:

### 1. Latency vs Request Rate (QPS)
This chart shows how different latency metrics (TTFT, ITL, Norm. TPOT) scale as the request rate increases.

![Latency vs QPS](./images/latency_vs_qps.png)

### 2. Throughput vs Request Rate (QPS)
This chart shows how input, output, and total token throughput scale with the request rate.

![Throughput vs QPS](./images/throughput_vs_qps.png)

### 3. Goodput vs Request Rate (QPS)
This chart shows the percentage of requests that met the goodput constraints (Goodput %) and the rate of good requests as QPS increases.

![Goodput vs QPS](./images/goodput_vs_qps.png)

### 4. Latency vs Throughput Curve
This chart plots throughput against latency, which is useful for finding the "knee" where latency starts to degrade rapidly as throughput increases.

![Throughput vs Latency](./images/throughput_vs_latency.png)
