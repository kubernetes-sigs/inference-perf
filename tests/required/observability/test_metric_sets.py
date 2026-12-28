# Copyright 2026 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The metric sets under observability/metrics/sets: values, gating and naming.

Each hook is driven with hand-built RequestLifecycleMetrics whose expected
values are computable by hand, and latency values are checked against the
same derivation the report uses.
"""

import time
from typing import Dict, List, Mapping, Optional, Tuple

import pytest
from prometheus_client import Counter, Gauge, Histogram  # noqa: TID251 (throwaway metrics for these tests)
from prometheus_client.exposition import generate_latest

from inference_perf.apis.base import (
    STAGE_TEARDOWN_CANCELLED_ERROR_TYPE,
    ErrorResponseInfo,
    InferenceInfo,
    RequestLifecycleMetric,
    StreamedResponseMetrics,
    UnaryResponseMetrics,
)
from inference_perf.config import (
    APIConfig,
    Config,
    LoadConfig,
    ReportConfig,
    RequestLifecycleMetricsReportConfig,
    StageGenType,
    StandardLoadStage,
    SweepConfig,
)
from inference_perf.observability.metrics import (
    MetricSpec,
    MetricsHub,
    MetricStability,
    RunContext,
    StageContext,
    build_metrics,
)
from inference_perf.observability.metrics.sets import ALL_SPECS, core
from inference_perf.observability.metrics.sets.core import output_len_by_channel
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.reportgen.base import series_values
from inference_perf.utils.numeric.expression import SERIES, SIGNALS
from inference_perf.utils.numeric.expression.measured import PHASES, SIGNAL_LABELS, STATUSES


# Builds one streamed request: scheduled and started at 10.0s, four chunks at
# 10.5/11.0/11.5/12.0s, ends at 12.0s, 11 prompt tokens and 5 client-counted output
# tokens. Pass scheduled= to send it late, server_completion_tokens to make the server
# report a different output count, or error= to turn it into a failure.
def _streamed(
    stage_id: int = 0,
    scheduled: Optional[float] = None,
    start: float = 10.0,
    token_times: Optional[List[float]] = None,
    end: float = 12.0,
    client_output_tokens: int = 5,
    server_completion_tokens: Optional[int] = None,
    input_tokens: int = 11,
    error: Optional[str] = None,
) -> RequestLifecycleMetric:
    usage = {"completion_tokens": server_completion_tokens} if server_completion_tokens is not None else None
    return RequestLifecycleMetric(
        stage_id=stage_id,
        scheduled_time=scheduled if scheduled is not None else start,
        start_time=start,
        end_time=end,
        request_data="r",
        info=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=input_tokens)),
            response_metrics=StreamedResponseMetrics(
                output_tokens=client_output_tokens,
                server_usage=usage,
                output_token_times=token_times if token_times is not None else [10.5, 11.0, 11.5, 12.0],
                chunk_times=token_times if token_times is not None else [10.5, 11.0, 11.5, 12.0],
            ),
        ),
        error=ErrorResponseInfo(error_type=error, error_msg="boom") if error else None,
    )


# Builds one successful unary request: 0s to 1s, 3 prompt tokens, 5 output tokens
# and no token timeline, which is what makes TTFT and TPOT inapplicable.
def _unary(stage_id: int = 0, client_output_tokens: int = 5) -> RequestLifecycleMetric:
    return RequestLifecycleMetric(
        stage_id=stage_id,
        scheduled_time=0.0,
        start_time=0.0,
        end_time=1.0,
        request_data="r",
        info=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=3)),
            response_metrics=UnaryResponseMetrics(output_tokens=client_output_tokens),
        ),
        error=None,
    )


# A hub built from a streaming run of `stages` identical 1 req/s, 1s stages, so the
# streaming-only latency metrics are exported and stage labels 0..stages-1 exist.
# use_server_output_tokens sets the report flag the token-based metrics follow.
def _streaming_hub(stages: int = 1, use_server_output_tokens: bool = False) -> MetricsHub:
    config = Config(
        api=APIConfig(streaming=True),
        load=LoadConfig(stages=[StandardLoadStage(rate=1, duration=1)] * stages),
        report=ReportConfig(
            request_lifecycle=RequestLifecycleMetricsReportConfig(use_server_output_tokens=use_server_output_tokens)
        ),
    )
    return build_metrics(config)


# Reads one series out of the hub's registry by metric name and labels. Returns None
# when the series does not exist, which is how absence gets asserted.
def _sample(hub: MetricsHub, name: str, **labels: str) -> Optional[float]:
    return hub.registry.get_sample_value(name, labels or None)


# --- run and stage state -----------------------------------------------------


# A 3-stage run whose RunContext reports 5 requests queued, 3 waiting and 1 streaming. Expects
# stages to read 0 before the run starts and 3 after, and the in-flight and queued gauges to
# track the probe live: waiting 3, streaming 1, queued 5, then all 0 once the probe reports
# nothing, without any metric call.
def test_stage_count_and_request_phases_come_from_run_context() -> None:
    hub = _streaming_hub(stages=3)
    assert _sample(hub, "inference_perf_stages") == 0.0
    phases = {"queued": 5, "waiting": 3, "streaming": 1}
    hub.on_run_start(
        RunContext(
            config=Config(load=LoadConfig(stages=[StandardLoadStage(rate=1, duration=1)] * 3)),
            requests_by_phase=lambda: phases,
        )
    )
    assert _sample(hub, "inference_perf_stages") == 3.0
    assert _sample(hub, "inference_perf_requests_in_flight", phase="waiting") == 3.0
    assert _sample(hub, "inference_perf_requests_in_flight", phase="streaming") == 1.0
    assert _sample(hub, "inference_perf_requests_queued") == 5.0
    phases = {}
    assert _sample(hub, "inference_perf_requests_in_flight", phase="waiting") == 0.0
    assert _sample(hub, "inference_perf_requests_in_flight", phase="streaming") == 0.0
    assert _sample(hub, "inference_perf_requests_queued") == 0.0


# The phase label of the in-flight gauge takes exactly the values a condition may select.
def test_in_flight_phase_values_are_the_ones_a_condition_selects() -> None:
    hub = _streaming_hub()
    hub.on_run_start(RunContext(config=Config()))
    written = {
        sample.labels["phase"]
        for family in hub.registry.collect()
        for sample in family.samples
        if sample.name == "inference_perf_requests_in_flight"
    }
    assert written == set(PHASES)


# A sweep run: the config has no stages, and the load generator's stage count goes
# from 0 to 4 once its saturation probe generates them. Expects stages to read 0
# at run start and 4 afterwards, from the probe rather than from the config.
def test_stage_count_follows_stages_generated_after_run_start() -> None:
    hub = _streaming_hub()
    generated: List[StandardLoadStage] = []
    hub.on_run_start(
        RunContext(
            config=Config(load=LoadConfig(sweep=SweepConfig(type=StageGenType.LINEAR))),
            stage_count=lambda: len(generated),
        )
    )
    assert _sample(hub, "inference_perf_stages") == 0.0
    generated.extend([StandardLoadStage(rate=1, duration=1)] * 4)
    assert _sample(hub, "inference_perf_stages") == 4.0


# Ends stage 0 having lost two workers (a RuntimeError crash and a SIGKILL) and
# stage 1 having lost none. Expects one series per cause on stage 0, each at 1.0,
# and no series at all for stage 1: a stage that kept its workers must not create
# a zero sample that looks like a measured absence of failure.
def test_workers_lost_counts_one_series_per_cause() -> None:
    hub = _streaming_hub()
    assert _sample(hub, "inference_perf_workers_lost_total", stage="0", cause="RuntimeError") is None

    hub.on_stage_end(StageContext(stage_id=0, workers_lost=lambda: ("RuntimeError", "SIGKILL")))
    assert _sample(hub, "inference_perf_workers_lost_total", stage="0", cause="RuntimeError") == 1.0
    assert _sample(hub, "inference_perf_workers_lost_total", stage="0", cause="SIGKILL") == 1.0

    hub.on_stage_end(StageContext(stage_id=1))
    assert _sample(hub, "inference_perf_workers_lost_total", stage="1", cause="RuntimeError") is None


# Ends stage 0 with stop reason 'error_limit' and stage 1 with none. Expects one
# stage_stops series on stage 0 at 1.0 under that reason, and no series for stage 1:
# a stage that reports no reason must not create a zero sample.
def test_stage_stops_counts_the_reason_a_stage_ended() -> None:
    hub = _streaming_hub()
    assert _sample(hub, "inference_perf_stage_stops_total", stage="0", reason="error_limit") is None

    hub.on_stage_end(StageContext(stage_id=0, stop_reason=lambda: "error_limit"))
    assert _sample(hub, "inference_perf_stage_stops_total", stage="0", reason="error_limit") == 1.0

    hub.on_stage_end(StageContext(stage_id=1))
    assert _sample(hub, "inference_perf_stage_stops_total", stage="1", reason="error_limit") is None
    assert _sample(hub, "inference_perf_stage_stops_total", stage="1", reason="duration") is None


# Ends one stage that lost two workers to the same cause. Expects the two deaths
# to add up on a single series rather than overwrite each other.
def test_workers_lost_accumulates_repeats_of_one_cause() -> None:
    hub = _streaming_hub()
    hub.on_stage_end(StageContext(stage_id=0, workers_lost=lambda: ("RuntimeError", "RuntimeError")))
    assert _sample(hub, "inference_perf_workers_lost_total", stage="0", cause="RuntimeError") == 2.0


# Starts stage 0, ends it, then starts stage 1. Expects no stage="0" series at all
# before it starts, then running=1 with a start timestamp, then running=0 with an
# end timestamp at or after it, and stage 0 staying at 0 once stage 1 is running.
def test_stage_gauges_follow_transitions() -> None:
    hub = _streaming_hub()
    assert _sample(hub, "inference_perf_stage_running", stage="0") is None, "no series before the stage starts"

    before = time.time()
    hub.on_stage_start(StageContext(stage_id=0))
    assert _sample(hub, "inference_perf_stage_running", stage="0") == 1.0
    started = _sample(hub, "inference_perf_stage_start_timestamp_seconds", stage="0")
    assert started is not None and before <= started <= time.time()
    assert _sample(hub, "inference_perf_stage_end_timestamp_seconds", stage="0") is None

    hub.on_stage_end(StageContext(stage_id=0))
    assert _sample(hub, "inference_perf_stage_running", stage="0") == 0.0
    ended = _sample(hub, "inference_perf_stage_end_timestamp_seconds", stage="0")
    assert ended is not None and ended >= started

    hub.on_stage_start(StageContext(stage_id=1))
    assert _sample(hub, "inference_perf_stage_running", stage="1") == 1.0
    assert _sample(hub, "inference_perf_stage_running", stage="0") == 0.0


# --- request outcomes and tokens ------------------------------------------------


# Every requests_total series of the hub as {(status, error_type): value}, for stage 0.
def _requests_by_status(hub: MetricsHub) -> Dict[tuple[str, str], float]:
    return {
        (sample.labels["status"], sample.labels["error_type"]): sample.value
        for family in hub.registry.collect()
        for sample in family.samples
        if sample.name == "inference_perf_requests_total" and sample.labels["stage"] == "0"
    }


# Four stage-0 requests: two HTTP 503 failures, one TimeoutError, one success.
# Expects requests_total to read 2 for failure "HTTP Error 503", 1 for failure "TimeoutError"
# and 1 for success with an empty error_type, and nothing else.
def test_failures_counted_by_class_and_successes_carry_no_error_type() -> None:
    hub = _streaming_hub()
    hub.observe_request(_streamed(error="HTTP Error 503"))
    hub.observe_request(_streamed(error="HTTP Error 503"))
    hub.observe_request(_streamed(error="TimeoutError"))
    hub.observe_request(_streamed())

    assert _requests_by_status(hub) == {
        ("failure", "HTTP Error 503"): 2.0,
        ("failure", "TimeoutError"): 1.0,
        ("success", ""): 1.0,
    }


# Three stage-0 requests: one HTTP 503 failure, one cancelled at stage teardown, one
# success. Expects requests_total 1 each for failure, cancelled and success, with the
# cancellation carrying an empty error_type like the success, so it is not counted as an error class.
def test_cancelled_requests_are_their_own_status_and_not_errors() -> None:
    hub = _streaming_hub()
    hub.observe_request(_streamed(error="HTTP Error 503"))
    hub.observe_request(_streamed(error=STAGE_TEARDOWN_CANCELLED_ERROR_TYPE))
    hub.observe_request(_streamed())

    assert _requests_by_status(hub) == {
        ("failure", "HTTP Error 503"): 1.0,
        ("cancelled", ""): 1.0,
        ("success", ""): 1.0,
    }
    assert STAGE_TEARDOWN_CANCELLED_ERROR_TYPE not in generate_latest(hub.registry).decode()


# One success the client counts as 5 output tokens and the server as 8, then one with
# no server count. Expects the counter to add 5 + 5 = 10 with use_server_output_tokens
# off and 8 + 5 = 13 with it on: the count the report's output_tokens_per_sec uses.
@pytest.mark.parametrize(("use_server_output_tokens", "expected"), [(False, 10.0), (True, 13.0)])
def test_output_token_counter_follows_use_server_output_tokens(use_server_output_tokens: bool, expected: float) -> None:
    hub = _streaming_hub(use_server_output_tokens=use_server_output_tokens)
    hub.observe_request(_streamed(client_output_tokens=5, server_completion_tokens=8))
    hub.observe_request(_streamed(client_output_tokens=5))

    assert _sample(hub, "inference_perf_output_tokens_total", stage="0") == expected


# Stage 0 gets 11+5 tokens, then 13 prompt with the server reporting 8 output, then
# a 100/100 failure; stage 1 gets 2+3. Expects prompt 24 and output 10 for stage 0
# (the failure counted nowhere, the client's 5 counted as the report does by default)
# and 2 and 3 for stage 1.
def test_token_counters_sum_successful_requests_only() -> None:
    hub = _streaming_hub()
    hub.observe_request(_streamed(input_tokens=11, client_output_tokens=5))
    hub.observe_request(_streamed(input_tokens=13, client_output_tokens=5, server_completion_tokens=8))
    hub.observe_request(_streamed(input_tokens=100, client_output_tokens=100, error="TimeoutError"))
    hub.observe_request(_streamed(stage_id=1, input_tokens=2, client_output_tokens=3))

    assert _sample(hub, "inference_perf_prompt_tokens_total", stage="0") == 24.0
    assert _sample(hub, "inference_perf_output_tokens_total", stage="0") == 10.0
    assert _sample(hub, "inference_perf_prompt_tokens_total", stage="1") == 2.0
    assert _sample(hub, "inference_perf_output_tokens_total", stage="1") == 3.0


# --- output channels (#1039) ----------------------------------------------------


# Stands in for the per-channel split #917 stores: output_len_by_channel returns the
# split given for each request's response, and None for any other response.
def _route_splits(monkeypatch: pytest.MonkeyPatch, *pairs: Tuple[RequestLifecycleMetric, Mapping[str, int]]) -> None:
    table = {id(metric.info.response_metrics): split for metric, split in pairs}

    def fake(response_metrics: object) -> Optional[Mapping[str, int]]:
        return table.get(id(response_metrics))

    monkeypatch.setattr(core, "output_len_by_channel", fake)


# Feeds a response with no stored split, which is every response until #917 lands.
# Expects None, and no per-channel series after the hub observes it.
def test_output_channels_absent_without_a_split() -> None:
    request = _streamed(client_output_tokens=41)
    assert output_len_by_channel(request.info.response_metrics) is None
    assert output_len_by_channel(None) is None
    hub = _streaming_hub()
    hub.observe_request(request)
    assert _sample(hub, "inference_perf_output_len_tokens_total", stage="0", channel="text") is None
    assert _sample(hub, "inference_perf_output_len_requests_total", stage="0", channel="tool") is None


# One turn that answers in 4 text tokens after 26 reasoning tokens and a 15-token
# tool call. Expects each channel's count in output_len and one request on each, and
# the exposition, HELP lines included, to name the token counter
# inference_perf_output_len_tokens_total and never inference_perf_output_len_total.
def test_output_channels_count_one_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    turn = _streamed(client_output_tokens=45)
    _route_splits(monkeypatch, (turn, {"text": 4, "reasoning": 26, "tool": 15}))
    hub = _streaming_hub()
    hub.observe_request(turn)
    for channel, tokens in (("text", 4.0), ("reasoning", 26.0), ("tool", 15.0)):
        assert _sample(hub, "inference_perf_output_len_tokens_total", stage="0", channel=channel) == tokens
        assert _sample(hub, "inference_perf_output_len_requests_total", stage="0", channel=channel) == 1.0
    body = generate_latest(hub.registry).decode()
    assert "inference_perf_output_len_tokens_total{" in body
    assert "rate(inference_perf_output_len_tokens_total)" in body
    assert "inference_perf_output_len_total" not in body


# Stage 0: the turn above, a 1-token text-only turn and a failed turn that had split 7/7/7.
# Stage 1: a tool-only turn of 9. Expects text 5 over 2 requests, reasoning 26 over 1
# and tool 15 over 1 in stage 0, the failure counted nowhere, a zero series for the
# channels stage 1 did not use, and tool 9 over 1 there.
def test_output_channels_sum_successes_and_count_only_used_channels(monkeypatch: pytest.MonkeyPatch) -> None:
    full = _streamed(client_output_tokens=45)
    text_only = _streamed(client_output_tokens=1)
    failed = _streamed(client_output_tokens=21, error="TimeoutError")
    tool_only = _streamed(stage_id=1, client_output_tokens=9)
    _route_splits(
        monkeypatch,
        (full, {"text": 4, "reasoning": 26, "tool": 15}),
        (text_only, {"text": 1, "reasoning": 0}),
        (failed, {"text": 7, "reasoning": 7, "tool": 7}),
        (tool_only, {"tool": 9}),
    )
    hub = _streaming_hub(stages=2)
    for request in (full, text_only, failed, tool_only):
        hub.observe_request(request)

    assert _sample(hub, "inference_perf_output_len_tokens_total", stage="0", channel="text") == 5.0
    assert _sample(hub, "inference_perf_output_len_requests_total", stage="0", channel="text") == 2.0
    assert _sample(hub, "inference_perf_output_len_tokens_total", stage="0", channel="reasoning") == 26.0
    assert _sample(hub, "inference_perf_output_len_requests_total", stage="0", channel="reasoning") == 1.0
    assert _sample(hub, "inference_perf_output_len_tokens_total", stage="0", channel="tool") == 15.0
    assert _sample(hub, "inference_perf_output_len_requests_total", stage="0", channel="tool") == 1.0
    assert _sample(hub, "inference_perf_output_len_tokens_total", stage="1", channel="tool") == 9.0
    assert _sample(hub, "inference_perf_output_len_requests_total", stage="1", channel="tool") == 1.0
    for channel in ("text", "reasoning"):
        assert _sample(hub, "inference_perf_output_len_tokens_total", stage="1", channel=channel) == 0.0
        assert _sample(hub, "inference_perf_output_len_requests_total", stage="1", channel=channel) == 0.0


# --- latency ------------------------------------------------------------------


# One streamed request, start 10.0, chunks 10.5..12.0, end 12.0, the client counts 5
# output tokens and the server 4. Expects latency 2.0, TTFT 0.5 and TPOT
# (12.0 - 10.5) / (5 - 1) = 0.375 with use_server_output_tokens off, or
# (12.0 - 10.5) / (4 - 1) = 0.5 with it on: the arithmetic and count the report use.
@pytest.mark.parametrize(("use_server_output_tokens", "tpot"), [(False, 0.375), (True, 0.5)])
def test_latency_histograms_match_report_derivation(use_server_output_tokens: bool, tpot: float) -> None:
    hub = _streaming_hub(use_server_output_tokens=use_server_output_tokens)
    hub.observe_request(_streamed(start=10.0, token_times=[10.5, 11.0, 11.5, 12.0], end=12.0, server_completion_tokens=4))

    assert _sample(hub, "inference_perf_request_latency_seconds_count", stage="0") == 1.0
    assert _sample(hub, "inference_perf_request_latency_seconds_sum", stage="0") == pytest.approx(2.0)
    assert _sample(hub, "inference_perf_time_to_first_token_seconds_count", stage="0") == 1.0
    assert _sample(hub, "inference_perf_time_to_first_token_seconds_sum", stage="0") == pytest.approx(0.5)
    assert _sample(hub, "inference_perf_time_per_output_token_seconds_count", stage="0") == 1.0
    assert _sample(hub, "inference_perf_time_per_output_token_seconds_sum", stage="0") == pytest.approx(tpot)


# A success scheduled at 9.9 and sent at 10.0, ending at 12.0 with 5 client tokens, and a
# failure scheduled at 10.0 and sent at 10.25. Expects NTPOT observed once, 2.0 / 5 = 0.4,
# and schedule delay observed for both, summing 0.1 + 0.25 = 0.35.
def test_ntpot_and_schedule_delay_histograms() -> None:
    hub = _streaming_hub()
    hub.observe_request(_streamed(scheduled=9.9, start=10.0, end=12.0, client_output_tokens=5))
    hub.observe_request(_streamed(scheduled=10.0, start=10.25, error="TimeoutError"))

    assert _sample(hub, "inference_perf_normalized_time_per_output_token_seconds_count", stage="0") == 1.0
    assert _sample(hub, "inference_perf_normalized_time_per_output_token_seconds_sum", stage="0") == pytest.approx(0.4)
    assert _sample(hub, "inference_perf_schedule_delay_seconds_count", stage="0") == 2.0
    assert _sample(hub, "inference_perf_schedule_delay_seconds_sum", stage="0") == pytest.approx(0.35)


# A request that finished 2s ago on the perf_counter clock, then a failure that finished
# 1s ago. Expects the stage's last completion gauge to read the Unix time of the later
# one, time.time() - 1.0, within 50ms.
def test_last_completion_timestamp_is_the_unix_time_the_last_request_finished() -> None:
    hub = _streaming_hub()
    now = time.perf_counter()
    hub.observe_request(_streamed(start=now - 3.0, token_times=[now - 2.5], end=now - 2.0))
    hub.observe_request(_streamed(start=now - 2.0, end=now - 1.0, error="TimeoutError"))

    assert _sample(hub, "inference_perf_last_completion_timestamp_seconds", stage="0") == pytest.approx(
        time.time() - 1.0, abs=0.05
    )


# A request that finished 1s ago, then the result of one that finished 2s ago: the
# collector hands results over in queue order, so an older one can arrive late.
# Expects the gauge to stay on the later finish, time.time() - 1.0, within 50ms.
def test_last_completion_timestamp_keeps_the_latest_finish_when_an_older_result_arrives_late() -> None:
    hub = _streaming_hub()
    now = time.perf_counter()
    hub.observe_request(_streamed(start=now - 2.0, token_times=[now - 1.5], end=now - 1.0))
    hub.observe_request(_streamed(start=now - 3.0, token_times=[now - 2.5], end=now - 2.0))

    assert _sample(hub, "inference_perf_last_completion_timestamp_seconds", stage="0") == pytest.approx(
        time.time() - 1.0, abs=0.05
    )


# Stage 0 finishes a request 3s ago, stage 1 one 1s ago, then a stage 0 result from 2s ago
# arrives. Expects each stage to keep its own latest finish: stage 0 at time.time() - 2.0
# and stage 1 at time.time() - 1.0, within 50ms.
def test_last_completion_timestamp_is_kept_per_stage() -> None:
    hub = _streaming_hub(stages=2)
    now = time.perf_counter()
    hub.observe_request(_streamed(stage_id=0, start=now - 4.0, token_times=[now - 3.5], end=now - 3.0))
    hub.observe_request(_streamed(stage_id=1, start=now - 2.0, token_times=[now - 1.5], end=now - 1.0))
    hub.observe_request(_streamed(stage_id=0, start=now - 3.0, token_times=[now - 2.5], end=now - 2.0))

    assert _sample(hub, "inference_perf_last_completion_timestamp_seconds", stage="0") == pytest.approx(
        time.time() - 2.0, abs=0.05
    )
    assert _sample(hub, "inference_perf_last_completion_timestamp_seconds", stage="1") == pytest.approx(
        time.time() - 1.0, abs=0.05
    )


# A malformed metric whose valuation raises before on_request runs must not advance the per-stage
# last-completion watermark and block later valid completions with smaller end_time values.
def test_failed_valuation_does_not_poison_last_completion_watermark(monkeypatch: pytest.MonkeyPatch) -> None:
    from inference_perf.observability.metrics import registry as metrics_registry

    hub = _streaming_hub()
    now = time.perf_counter()
    real_series_values = series_values
    calls = {"n": 0}

    def flaky_series_values(metric: RequestLifecycleMetric, use_server: bool) -> dict[str, float]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return real_series_values(metric, use_server)

    monkeypatch.setattr(metrics_registry, "series_values", flaky_series_values)
    hub.observe_request(_streamed(start=now - 2.0, token_times=[now - 1.5], end=now + 100.0))
    assert _sample(hub, "inference_perf_last_completion_timestamp_seconds", stage="0") is None

    hub.observe_request(_streamed(start=now - 3.0, token_times=[now - 2.5], end=now - 1.0))
    assert _sample(hub, "inference_perf_last_completion_timestamp_seconds", stage="0") == pytest.approx(
        time.time() - 1.0, abs=0.05
    )


# Three requests: a failure, a one-token stream, and a zero-token stream. Expects
# latency observed twice (failures never), TTFT once (needs a first chunk) and TPOT
# never, since a single token gives no inter-token interval.
def test_latency_histograms_skip_failures_and_degenerate_streams() -> None:
    hub = _streaming_hub()
    hub.observe_request(_streamed(error="TimeoutError"))  # failed: nothing observed
    hub.observe_request(_streamed(token_times=[10.5], client_output_tokens=1))  # one token: TTFT yes, TPOT no
    hub.observe_request(_streamed(token_times=[], client_output_tokens=0))  # no tokens: latency only

    assert _sample(hub, "inference_perf_request_latency_seconds_count", stage="0") == 2.0
    assert _sample(hub, "inference_perf_time_to_first_token_seconds_count", stage="0") == 1.0
    assert _sample(hub, "inference_perf_time_per_output_token_seconds_count", stage="0") is None


# Builds one hub with streaming off and one with it on. Expects the unary hub to
# export request latency and output tokens (5.0) but no TTFT or TPOT series at all,
# and the streaming hub to export both.
def test_ttft_and_tpot_absent_on_unary_runs() -> None:
    unary = build_metrics(Config(api=APIConfig(streaming=False)))
    unary.observe_request(_unary())
    body = generate_latest(unary.registry).decode()
    assert "inference_perf_request_latency_seconds" in body
    assert "inference_perf_time_to_first_token_seconds" not in body
    assert "inference_perf_time_per_output_token_seconds" not in body
    assert _sample(unary, "inference_perf_output_tokens_total", stage="0") == 5.0

    streaming = _streaming_hub()
    body = generate_latest(streaming.registry).decode()
    assert "inference_perf_time_to_first_token_seconds" in body
    assert "inference_perf_time_per_output_token_seconds" in body


# --- expression terms ---------------------------------------------------------


# Walks ALL_SPECS for the series each metric declares. Expects every name in SERIES backed by
# exactly one metric, e.g. ttft by inference_perf_time_to_first_token_seconds.
def test_every_series_has_one_runtime_metric() -> None:
    backed = [spec.series for spec in ALL_SPECS if spec.series is not None]
    assert sorted(backed) == sorted(SERIES), f"backed {sorted(backed)}, series {sorted(SERIES)}"


# Walks ALL_SPECS for the signals each metric declares. Expects every name in SIGNALS backed by
# exactly one metric: completed and errors both by inference_perf_requests, the other three by their own.
def test_every_signal_has_one_runtime_metric() -> None:
    backed = [signal for spec in ALL_SPECS for signal in spec.signals]
    assert sorted(backed) == sorted(SIGNALS), f"backed {sorted(backed)}, signals {sorted(SIGNALS)}"
    assert next(spec.name for spec in ALL_SPECS if "errors" in spec.signals) == "inference_perf_requests"
    assert next(spec.name for spec in ALL_SPECS if "queued" in spec.signals) == "inference_perf_requests_queued"


# Walks SIGNAL_LABELS, e.g. completed by status. Expects the metric backing each signal to carry
# every label the signal can be read by, so completed{status="failure"} names a real series.
def test_every_signal_label_is_on_its_runtime_metric() -> None:
    for signal, labels in SIGNAL_LABELS.items():
        (spec,) = [spec for spec in ALL_SPECS if signal in spec.signals]
        assert set(labels) <= set(spec.labelnames), f"{signal}: {spec.name} lacks {set(labels) - set(spec.labelnames)}"


# One HTTP 503 failure, one request cancelled at stage teardown and one success. Expects the status
# label of requests_total to take exactly the values a condition may select: success, failure, cancelled.
def test_request_status_values_are_the_ones_a_condition_selects() -> None:
    hub = _streaming_hub()
    hub.observe_request(_streamed(error="HTTP Error 503"))
    hub.observe_request(_streamed(error=STAGE_TEARDOWN_CANCELLED_ERROR_TYPE))
    hub.observe_request(_streamed())

    written = {
        sample.labels["status"]
        for family in hub.registry.collect()
        for sample in family.samples
        if sample.name == "inference_perf_requests_total"
    }
    assert written == set(STATUSES)


# One success the client counts as 5 output tokens and the server as 8, with a 7-token prompt.
# Expects the prompt_tokens and output_tokens series to be what the two token counters add:
# 7 and 5 with use_server_output_tokens off, 7 and 8 with it on.
@pytest.mark.parametrize(("use_server_output_tokens", "output_tokens"), [(False, 5.0), (True, 8.0)])
def test_token_series_are_what_the_token_counters_add(use_server_output_tokens: bool, output_tokens: float) -> None:
    metric = _streamed(client_output_tokens=5, server_completion_tokens=8)
    metric.info.request_metrics.text.input_tokens = 7
    hub = _streaming_hub(use_server_output_tokens=use_server_output_tokens)
    hub.observe_request(metric)

    values = series_values(metric, use_server_output_tokens)
    assert (values["prompt_tokens"], values["output_tokens"]) == (7.0, output_tokens)
    assert _sample(hub, "inference_perf_prompt_tokens_total", stage="0") == values["prompt_tokens"]
    assert _sample(hub, "inference_perf_output_tokens_total", stage="0") == values["output_tokens"]


# A spec declaring series="ttfb" or signals=("unknown",), which are not known names. Expects ValueError.
def test_spec_with_an_unknown_series_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown series 'ttfb'"):
        MetricSpec(name="inference_perf_x_seconds", documentation="x", metric_type=Histogram, series="ttfb")
    with pytest.raises(ValueError, match=r"unknown signal\(s\) \['unknown'\]"):
        MetricSpec(name="inference_perf_x_total", documentation="x", metric_type=Gauge, signals=("unknown",))


# --- conventions (the checkable half of #628) -----------------------------------

# "cause" is bounded the same way "error_type" is: an exception class name, a
# signal name, or an exit code, never a message or an id. "channel" is one of
# text, reasoning and tool; "modality" is one of image, video or audio. "phase"
# is waiting or streaming. "reason" is one of the stop_conditions rule names
# configured for that stage, or one of the five built-in stop reasons: duration,
# stop_condition, failed, timed_out, interrupted.
ALLOWED_LABELS = {"stage", "status", "error_type", "cause", "channel", "modality", "phase", "reason"}

# A histogram observes one quantity per request or media instance, named by its
# unit: a base unit (seconds, bytes) or a plain count of something (pixels, frames).
HISTOGRAM_UNIT_SUFFIXES = ("_seconds", "_bytes", "_pixels", "_frames")


# Walks every spec in ALL_SPECS. Expects unique inference_perf_-prefixed names with
# no hand-written _total suffix, labels drawn only from the allowlist, histograms
# named by their unit with explicit buckets, timestamps named _timestamp_seconds, and a
# non-empty description on each.
def test_all_specs_follow_naming_and_label_conventions() -> None:
    names = [spec.name for spec in ALL_SPECS]
    assert len(names) == len(set(names))
    for spec in ALL_SPECS:
        assert spec.name.startswith("inference_perf_"), spec.name
        assert not spec.name.endswith("_total"), f"{spec.name}: prometheus_client appends _total to counters"
        assert set(spec.labelnames) <= ALLOWED_LABELS, f"{spec.name}: labels must be bounded and from the allowlist"
        if spec.metric_type is Histogram:
            assert spec.name.endswith(HISTOGRAM_UNIT_SUFFIXES), f"{spec.name}: histograms are named by their unit"
            assert spec.buckets is not None
        if spec.metric_type is Gauge and "timestamp" in spec.name:
            assert spec.name.endswith("_timestamp_seconds"), spec.name
        assert spec.metric_type in (Counter, Gauge, Histogram)
        assert spec.documentation.strip()


# Metrics promoted past ALPHA, by spec name, with the level each one holds. The PR
# that changes stability= on a spec also adds the metric here, so a promotion cannot
# slip in through a spec edit alone. The policy is the Stability section of
# docs/runtime_metrics.md.
PROMOTED: Dict[str, MetricStability] = {}


# Reads the stability level off every spec in ALL_SPECS. Expects every spec not in
# PROMOTED to be ALPHA and every promoted one to hold exactly the level listed, so a
# spec edit that promotes or demotes a metric fails until this list says so too.
def test_promotions_are_listed_here() -> None:
    for spec in ALL_SPECS:
        expected = PROMOTED.get(spec.name, MetricStability.ALPHA)
        assert spec.stability is expected, (
            f"{spec.name}: stability={spec.stability.value}, the promoted list says {expected.value}. "
            "Promotion is a release decision, see the Stability section of docs/runtime_metrics.md."
        )


# Builds the set of spec names and checks PROMOTED against it. Expects no entry for
# a metric that no longer exists, so a removed or renamed metric cannot leave a
# stale promotion behind.
def test_promoted_list_names_only_real_metrics() -> None:
    assert set(PROMOTED) <= {spec.name for spec in ALL_SPECS}
