# Inference-Perf Runtime Metrics

These are the Prometheus metrics inference-perf can export about its own runtime over an HTTP `/metrics` endpoint. They are distinct from the metrics inference-perf scrapes from the model server under test and from the benchmark result definitions in [metrics.md](./metrics.md).

This document is automatically generated from the metric specs under `inference_perf/observability/metrics/sets/`. Do not edit it by hand; run `pdm run update:runtime-metrics` after changing the specs.

Every metric the endpoint can expose has a row below, and nothing else can be exposed: `pdm run check:runtime-metrics` scrapes a registry built with all config gating bypassed and fails if that exposition and this table disagree in either direction. It runs inside `pdm run validate`, which is merge-blocking.

## Stability

Every metric declares a stability level, and that level is prepended to the metric's HELP text, so a scrape says what is promised without anyone having to find this file:

- `ALPHA`: May be renamed, relabeled or removed in any release, with no notice.
- `BETA`: Labels may still change, but no rename or removal without a release that deprecates it first.
- `STABLE`: Name, type and label names are fixed for the current major version.

Promotion is per metric, one `stability=` on its spec, never a blanket graduation of the set. The level appears only in the HELP text, never in a metric name and never in a label, so promoting a metric does not break the queries or dashboards written against it.

### Promotion

A promotion is an ordinary PR. It changes `stability=` on the spec, adds the metric to the promoted list in `tests/required/observability/test_metric_sets.py`, regenerates this doc, and says in its description what reads the metric. It is reviewed like any other change and ships in the next minor release, named in the release notes. A promotion never lands in a patch release, and nothing is promoted before v1.0.0.

The evidence for promotion is use, not age:

- `ALPHA` to `BETA`: something outside this repo reads the metric by name from a released version. A dashboard, an alert rule, a recording rule, a benchmark harness. The PR links to it.
- `BETA` to `STABLE`: the metric has been `BETA` for at least one minor release with no change to its name, type or labels, and is still read.

Nothing is demoted. A `STABLE` metric that needs a different shape is added under a new name beside the old one, and the old one is removed only in the next major version. A `BETA` metric that needs renaming or removal keeps the old name exported for one more release, as its promise says.

## Queries

The endpoint is up while the run is and, after it, for `observability.metrics.linger_seconds` (default 30), so a scraper can collect the final values. Set `linger_seconds` to at least the scrape interval, and keep the scrape interval short relative to the stage length. See [config.md](./config.md#observability) for turning the endpoint on and the Helm chart README for scrape configs. A few starting points, all per stage:

```promql
# request throughput, successes and failures together
sum by (stage) (rate(inference_perf_requests_total[1m]))

# failure ratio
sum by (stage) (rate(inference_perf_requests_total{status="failure"}[1m]))
  / sum by (stage) (rate(inference_perf_requests_total[1m]))

# failures by class, the same string the report shortens into its by_label keys
sum by (stage, error_type) (increase(inference_perf_requests_total{status="failure"}[5m]))

# p99 time to first token, streaming runs only
histogram_quantile(0.99, sum by (stage, le) (rate(inference_perf_time_to_first_token_seconds_bucket[1m])))
```

## Metrics

| Metric | Type | Stability | Labels | Exported | Description |
| --- | --- | --- | --- | --- | --- |
| `inference_perf_run_elapsed_seconds` | Gauge | `ALPHA` | none | Always | Wall-clock seconds elapsed since the benchmark run started; 0 until the run starts. |
| `inference_perf_stages` | Gauge | `ALPHA` | none | Always | Number of load stages the run executes. On a sweep run this is 0 until the saturation probe has generated the stages. |
| `inference_perf_stage_running` | Gauge | `ALPHA` | `stage` | Always | 1 while the stage is executing, 0 once it has ended. A stage that has not started has no series. |
| `inference_perf_stage_start_timestamp_seconds` | Gauge | `ALPHA` | `stage` | Always | Unix time at which the stage started. |
| `inference_perf_stage_end_timestamp_seconds` | Gauge | `ALPHA` | `stage` | Always | Unix time at which the stage ended, whether it completed or was cut short. |
| `inference_perf_requests_in_flight` | Gauge | `ALPHA` | `phase` | Always | Requests sent to the server and not yet finished, sampled at scrape time, by phase: waiting (no token received yet) or streaming (first token received). A request that is not streamed stays in waiting until it finishes. |
| `inference_perf_requests_queued` | Gauge | `ALPHA` | none | Always | Requests of the running stage that are due by their schedule and not yet sent, sampled at scrape time. Above 0 the load generator is behind its schedule. 0 for stages with no send schedule (concurrent and session stages) and for num_workers 0. |
| `inference_perf_requests_total` | Counter | `ALPHA` | `stage`, `status`, `error_type` | Always | Request attempts that have completed, by stage and final status: success, failure, or cancelled (still in flight when the stage's teardown grace ran out). A failure also carries its error class in error_type (the client's exception class or 'HTTP Error <status>'); error_type is empty for the other two. Incremented when the attempt finishes, fails or is cancelled, not when it is sent. |
| `inference_perf_last_completion_timestamp_seconds` | Gauge | `ALPHA` | `stage` | Always | Unix time at which a request of the stage last finished, success or failure. |
| `inference_perf_workers_lost_total` | Counter | `ALPHA` | `stage`, `cause` | Always | Worker processes that died during the stage, by stage and cause (the exception class the worker reported, else the signal that killed it, else its exit code). The run replaces a dead worker and carries on, so a non-zero value marks a stage that did not offer the load it was configured for: its results are not comparable with a stage that kept every worker. |
| `inference_perf_stage_stops_total` | Counter | `ALPHA` | `stage`, `reason` | Always | Stages that ended, by stage and reason: the name of the stop_conditions entry that held, 'stop_condition' when a stage's single stop_condition held, 'duration' when a time-bounded stage ran to its deadline, or 'failed', 'timed_out' or 'interrupted' when the stage ended abnormally. A stage that finished its request, batch, or session count, replayed its trace (load type trace_replay), or ran out of corpus before its duration, is not counted. |
| `inference_perf_prompt_tokens_total` | Counter | `ALPHA` | `stage` | Always | Prompt tokens of successful requests by stage; rate() gives input throughput. |
| `inference_perf_output_tokens_total` | Counter | `ALPHA` | `stage` | Always | Output tokens of successful requests by stage; rate() gives output throughput. Counted as the report's output_tokens_per_sec counts them: the client-side count, or the server's reported count (usage.completion_tokens, or usage.output_tokens on the Anthropic Messages API) under report.request_lifecycle.use_server_output_tokens. |
| `inference_perf_stage_requests_planned` | Gauge | `ALPHA` | `stage` | Always | Requests the stage set out to issue. Absent for stages whose request count is not known up front. |
| `inference_perf_stage_requests_finished` | Gauge | `ALPHA` | `stage` | Always | Requests the stage is done with, whatever became of them, including any abandoned before dispatch. Read against inference_perf_stage_requests_planned for stage completion; this is the same count the stage's own termination check reads. |
| `inference_perf_stage_requests_skipped` | Gauge | `ALPHA` | `stage` | Always | Requests counted as finished that were never sent, because the session had already failed, the request could not be built, or the stage ended before they were dispatched. These produce no lifecycle metric, so they appear in no outcome counter and in no report. |
| `inference_perf_stage_sessions_planned` | Gauge | `ALPHA` | `stage` | Always | Sessions the stage set out to run. Only present for session-based stages. |
| `inference_perf_stage_sessions_finished` | Gauge | `ALPHA` | `stage` | Always | Sessions the stage is done with, including any skipped because their graph could not be built. Read against inference_perf_stage_sessions_planned for stage completion. |
| `inference_perf_stage_sessions_skipped` | Gauge | `ALPHA` | `stage` | Always | Sessions counted as finished whose graph could not be built, so they dispatched nothing and produced no session lifecycle metric. |
| `inference_perf_stage_duration_planned_seconds` | Gauge | `ALPHA` | `stage` | Always | Window a duration-bounded stage runs for. Only present for stages bounded by duration, which replay their corpus rather than working through a fixed session count. |
| `inference_perf_stage_elapsed_seconds` | Gauge | `ALPHA` | `stage` | Always | Time a duration-bounded stage has been dispatching, capped at its window. Read against inference_perf_stage_duration_planned_seconds for stage completion. |
| `inference_perf_stages_completed` | Gauge | `ALPHA` | none | Always | Stages that have ended, whether they completed or were cut short. Read against inference_perf_stages. |
| `inference_perf_request_latency_seconds` | Histogram | `ALPHA` | `stage` | Always | End-to-end latency of successful requests by stage. |
| `inference_perf_time_to_first_token_seconds` | Histogram | `ALPHA` | `stage` | Streaming runs only (api.streaming); unary responses have no token timeline. | Time to first token of successful streaming requests by stage: first generated token minus request start. |
| `inference_perf_time_per_output_token_seconds` | Histogram | `ALPHA` | `stage` | Streaming runs only (api.streaming); unary responses have no token timeline. | Time per output token of successful streaming requests by stage: (last chunk - first chunk) / (output tokens - 1), for requests with more than one output token. Output tokens are counted as the report counts them: the client-side count, or the server's under report.request_lifecycle.use_server_output_tokens. |
| `inference_perf_normalized_time_per_output_token_seconds` | Histogram | `ALPHA` | `stage` | Always | Request latency over output tokens of successful requests with output tokens, by stage. Output tokens are counted as for time per output token. |
| `inference_perf_schedule_delay_seconds` | Histogram | `ALPHA` | `stage` | Always | How late each request was sent against its schedule, by stage: request start minus scheduled time. Every request, successes and failures. |
| `inference_perf_input_media_total` | Counter | `ALPHA` | `stage`, `modality` | Always | Media instances sent on successful requests, by stage and modality (image, video, audio). |
| `inference_perf_input_media_bytes` | Histogram | `ALPHA` | `stage`, `modality` | Always | Encoded size of each media instance sent on a successful request, by stage and modality. An instance sent or returned as a URL has no size and is not observed. |
| `inference_perf_input_media_pixels` | Histogram | `ALPHA` | `stage`, `modality` | Always | Pixels of each image, or of one frame of each video, sent on a successful request, by stage and modality. |
| `inference_perf_input_media_seconds` | Histogram | `ALPHA` | `stage`, `modality` | Always | Duration of each audio or video instance sent on a successful request, by stage and modality. |
| `inference_perf_input_video_frames` | Histogram | `ALPHA` | `stage` | Always | Frames in each video sent on a successful request, by stage. |
| `inference_perf_output_media_total` | Counter | `ALPHA` | `stage`, `modality` | Always | Media instances received on successful requests, by stage and modality (image, video, audio). |
| `inference_perf_output_media_bytes` | Histogram | `ALPHA` | `stage`, `modality` | Always | Encoded size of each media instance received on a successful request, by stage and modality. An instance sent or returned as a URL has no size and is not observed. |
| `inference_perf_output_media_pixels` | Histogram | `ALPHA` | `stage`, `modality` | Always | Pixels of each image, or of one frame of each video, received on a successful request, by stage and modality. |
| `inference_perf_output_media_seconds` | Histogram | `ALPHA` | `stage`, `modality` | Always | Duration of each audio or video instance received on a successful request, by stage and modality. |
| `inference_perf_output_video_frames` | Histogram | `ALPHA` | `stage` | Always | Frames in each video received on a successful request, by stage. |
| `inference_perf_workers_expected` | Gauge | `ALPHA` | none | Coordinator role only (distributed.role == coordinator). | Number of remote worker pods configured for this run. |
| `inference_perf_workers_registered` | Gauge | `ALPHA` | none | Coordinator role only (distributed.role == coordinator). | Remote worker pods that have registered with the coordinator so far. |
| `inference_perf_workers_alive` | Gauge | `ALPHA` | none | Coordinator role only (distributed.role == coordinator). | Registered worker pods currently connected and within their heartbeat lease. |
| `inference_perf_workers_clock_skew_seconds` | Gauge | `ALPHA` | none | Coordinator role only (distributed.role == coordinator). | Maximum absolute calibrated clock offset observed across registered workers, in seconds. |
| `inference_perf_workers_max_lease_age_seconds` | Gauge | `ALPHA` | none | Coordinator role only (distributed.role == coordinator). | Seconds elapsed since the stalest live worker was last heard from by the coordinator. |
| `inference_perf_worker_chunks_received_total` | Counter | `ALPHA` | `stage` | Coordinator role only (distributed.role == coordinator). | Closed gzip request-log chunks recorded by the coordinator, by stage. |
| `inference_perf_run_failed` | Gauge | `ALPHA` | `cause` | Coordinator role only (distributed.role == coordinator). | Set to 1 when the coordinator aborts the run, labelled by bounded failure cause. |
| `inference_perf_worker_requests_planned` | Gauge | `ALPHA` | `stage` | Worker role only (distributed.role == worker). | Requests assigned to this worker pod for the stage. Absent for stages with no fixed shard count. |
| `inference_perf_worker_fenced` | Gauge | `ALPHA` | none | Worker role only (distributed.role == worker). | 1 once this worker has self-fenced due to lease expiry, coordinator abort, or stream loss; 0 otherwise. |
| `inference_perf_worker_lease_remaining_seconds` | Gauge | `ALPHA` | none | Worker role only (distributed.role == worker). | Seconds remaining before this worker's local heartbeat lease expires and triggers self-fencing. |
| `inference_perf_worker_chunk_compress_seconds` | Histogram | `ALPHA` | none | Worker role only (distributed.role == worker). | Time spent compressing and hashing each sealed artifact chunk on the worker. |
| `inference_perf_worker_chunk_upload_bytes_total` | Counter | `ALPHA` | `stage` | Worker role only (distributed.role == worker). | Compressed artifact chunk bytes successfully uploaded from this worker to the coordinator, by stage. |
| `inference_perf_worker_chunk_upload_failures_total` | Counter | `ALPHA` | `stage` | Worker role only (distributed.role == worker). | Artifact chunk uploads from this worker that failed or were rejected by the coordinator, by stage. |
| `inference_perf_worker_upload_queue_depth` | Gauge | `ALPHA` | none | Worker role only (distributed.role == worker). | Closed artifact chunks currently queued on this worker waiting to upload to the coordinator. |
