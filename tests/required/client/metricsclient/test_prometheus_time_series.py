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
"""Tests for run-wide Prometheus time-series collection and artifact generation."""

import json
import logging
from io import BytesIO
from unittest.mock import Mock, patch

import pytest
import requests
from pydantic import SecretStr, ValidationError

from inference_perf.apis import InferenceInfo, RequestLifecycleMetric
from inference_perf.client.modelserver.metrics import BaseMetrics, CounterMetric, GaugeMetric
from inference_perf.client.server_metrics.base import (
    PerfRuntimeParameters,
    StageRuntimeInfo,
    StageStatus,
)
from inference_perf.client.server_metrics.prometheus_client.base import PrometheusMetricsClient, PrometheusRangeSeries
from inference_perf.config import Config, PrometheusClientConfig
from inference_perf.config.client.filestorage.config import GoogleCloudStorageConfig
from inference_perf.config.reportgen.config import (
    PrometheusMetricsReportConfig,
    ReportConfig,
    RequestLifecycleMetricsReportConfig,
)
from inference_perf.metrics import RequestMetricCollector
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.reportgen.base import ReportGenerator
from inference_perf.reportgen.br.v0_2.adapter import build_resource_time_series, build_results

HTTP_POST = "inference_perf.client.server_metrics.prometheus_client.base.requests.post"


# Creates an authenticated client with a URL prefix.
def _client() -> PrometheusMetricsClient:
    return PrometheusMetricsClient(
        PrometheusClientConfig(url="https://example.test/prometheus/", bearer_token=SecretStr("token"), verify_ssl=False)
    )


# Produces a successful matrix response without a live Prometheus server.
def _response(*series: object) -> Mock:
    return Mock(content=json.dumps({"status": "success", "data": {"resultType": "matrix", "result": series}}).encode())


# The benchmark spans Unix seconds 100.25 to 105.5 and declares two server metric families.
def _runtime() -> PerfRuntimeParameters:
    return PerfRuntimeParameters(
        100.25,
        5.25,
        BaseMetrics(
            filters=['job="engine"'],
            custom_metrics={"requests": CounterMetric("server:requests"), "queue_length": GaugeMetric("server:queue")},
        ),
        {},
    )


# The POSTed range query keeps timestamps, replica labels, zero and full precision.
def test_collect_server_series_preserves_raw_samples() -> None:
    first = {"metric": {"__name__": "server:queue", "pod": "a"}, "values": [[100.25, "0"], [101.25, "0.123456789"]]}
    second = {"metric": {"__name__": "server:queue", "pod": "b"}, "values": [[101.25, "NaN"]]}
    response = _response(first, second)
    with patch(HTTP_POST, return_value=response) as post:
        result = _client().collect_server_time_series(_runtime(), step=1)
    assert result is not None
    assert [s.model_dump(mode="json", exclude_unset=True) for s in result] == [first, second]
    post.assert_called_once_with(
        "https://example.test/prometheus/api/v1/query_range",
        headers={"Authorization": "Bearer token"},
        data={
            "query": " or on(__name__) ".join(
                f'{name}{{job="engine"}}'
                for name in (
                    "server:queue",
                    "server:requests",
                    "server:requests_total",
                    "server_queue",
                    "server_requests",
                    "server_requests_total",
                )
            ),
            "start": 100.25,
            # The run's window plus the scrape that wait() slept for (default interval 15s + 2s buffer).
            "end": 122.5,
            "step": 1,
        },
        verify=False,
        timeout=30,
    )


# A valid empty matrix is not a failed request; the runner selector applies to the caller's names only.
def test_runner_uses_only_its_target_labels() -> None:
    names = ["inference_perf_stage_requests_finished", "inference_perf_request_latency_seconds_bucket"]
    with patch(HTTP_POST, return_value=_response()) as post:
        result = _client().collect_runner_time_series(_runtime(), 2, ['job="runner"', 'instance="a:9464"'], names)
    assert result == []
    selectors = post.call_args.kwargs["data"]["query"].split(" or on(__name__) ")
    assert selectors == [f'{name}{{job="runner",instance="a:9464"}}' for name in sorted(names)]


# No declared server metrics means no request; do not run an unscoped selector on shared Prometheus.
def test_empty_metadata_does_not_query() -> None:
    runtime = PerfRuntimeParameters(100, 5, BaseMetrics(), {})
    with patch(HTTP_POST) as post:
        assert _client().collect_server_time_series(runtime, 1) == []
    post.assert_not_called()


# No caller-supplied runner metric names means no range query.
def test_empty_runner_metric_names_do_not_query() -> None:
    with patch(HTTP_POST) as post:
        assert _client().collect_runner_time_series(_runtime(), 1, ['job="runner"'], []) == []
    post.assert_not_called()


# Log a bounded excerpt of upstream warnings without discarding a successful result.
def test_range_query_logs_bounded_warning_text(caplog: pytest.LogCaptureFixture) -> None:
    warnings = ["partial response", "x" * 600, "another warning", "omitted"]
    response = Mock(
        content=json.dumps({"status": "success", "data": {"resultType": "matrix", "result": []}, "warnings": warnings})
    )
    with patch(HTTP_POST, return_value=response):
        assert _client().execute_range_query("up", start=100, end=102, step=1) == []
    [message] = [m for m in caplog.messages if "returned 4 warnings:" in m]
    assert "partial response" in message
    assert len(message.split(": ", 1)[1]) == 500
    assert "omitted" not in message


# A non-matrix body or an instant vector is not an empty matrix.
@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b'{"status":"error","error":"bad query"}',
        b'{"status":"success","data":{"resultType":"vector","result":[]}}',
        b'{"status":"success","data":{"resultType":"matrix","result":[{"metric":{},"values":[[100,0]]}]}}',
        b'{"status":"success","data":{"resultType":"matrix","result":[{"metric":{},"histograms":[]}]}}',
    ],
)
def test_failed_range_query_is_missing(body: bytes) -> None:
    mock = Mock(content=body)
    with patch(HTTP_POST, return_value=mock):
        assert _client().execute_range_query("up", start=100, end=102, step=1) is None


# An HTTP failure is reported, not returned as an empty matrix.
def test_http_failure_is_missing() -> None:
    mock = Mock(ok=False, status_code=503, reason="Service Unavailable")
    mock.json.return_value = {"status": "error", "error": "query timed out"}
    with patch(HTTP_POST, return_value=mock):
        assert _client().execute_range_query("up", start=100, end=102, step=1) is None


# A rejected query logs the HTTP status and Prometheus' own error text so the cause is actionable.
def test_range_query_logs_status_and_error_text(caplog: pytest.LogCaptureFixture) -> None:
    mock = Mock(ok=False, status_code=422, reason="Unprocessable Entity")
    mock.json.return_value = {
        "status": "error",
        "errorType": "execution",
        "error": "exceeded maximum resolution of 11,000 points per timeseries",
    }
    with caplog.at_level(logging.ERROR), patch(HTTP_POST, return_value=mock):
        assert _client().execute_range_query("up", start=100, end=200, step=0.01) is None
    assert "HTTP 422" in caplog.text
    assert "exceeded maximum resolution of 11,000 points per timeseries" in caplog.text


# Fall back to the response body, even if it is empty, not JSON, or has no error key.
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b"proxy error", "proxy error"),
        (b"", "(empty body)"),
        (b'["bad"]', "['bad']"),
        (b'{"status":"error"}', "{'status': 'error'}"),
    ],
)
def test_range_query_logs_http_error_body_fallback(body: bytes, expected: str, caplog: pytest.LogCaptureFixture) -> None:
    response = requests.Response()
    response.status_code = 502
    response.reason = "Bad Gateway"
    response.raw = BytesIO(body)
    with patch(HTTP_POST, return_value=response):
        assert _client().execute_range_query("up", start=100, end=102, step=1) is None
    assert f"HTTP 502 Bad Gateway: {expected}" in caplog.text


# A connection error is logged and treated as missing, not raised into the run.
def test_connection_failure_is_missing(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR), patch(HTTP_POST, side_effect=requests.ConnectionError("refused")):
        assert _client().execute_range_query("up", start=100, end=102, step=1) is None
    assert "ConnectionError" in caplog.text and "refused" in caplog.text


# Bounds and step are validated before any HTTP request: unordered, non-finite or non-positive inputs raise.
@pytest.mark.parametrize(
    ("start", "end", "step"),
    [
        (float("nan"), 102, 1),
        (100, float("inf"), 1),
        (102, 100, 1),
        (100, 102, float("nan")),
        (100, 102, float("inf")),
        (100, 102, 0),
        (100, 102, -1),
    ],
)
def test_range_query_rejects_invalid_bounds(start: float, end: float, step: float) -> None:
    with patch(HTTP_POST) as post, pytest.raises(ValueError, match="range query"):
        _client().execute_range_query("up", start=start, end=end, step=step)
    post.assert_not_called()


# Negative and non-finite steps are rejected before a benchmark can use them.
@pytest.mark.parametrize("step", [0, -1, float("inf"), float("nan")])
def test_report_requires_positive_finite_step(step: float) -> None:
    with pytest.raises(ValidationError):
        PrometheusMetricsReportConfig(raw_time_series_interval=step)


# Refuse a runner selector that would accidentally match all runner instances.
@pytest.mark.parametrize("filters", [[], ["   "]])
def test_runner_matchers_cannot_be_empty(filters: list[str]) -> None:
    with pytest.raises(ValidationError):
        PrometheusMetricsReportConfig(runtime_metric_filters=filters)


# Either optional setting stays valid with export off, but logs a warning.
@pytest.mark.parametrize(("interval", "filters"), [(15, None), (None, ['job="runner"'])])
def test_time_series_options_warn_when_export_is_off(
    caplog: pytest.LogCaptureFixture, interval: float | None, filters: list[str] | None
) -> None:
    with caplog.at_level(logging.WARNING):
        config = PrometheusMetricsReportConfig(
            raw_time_series=False, raw_time_series_interval=interval, runtime_metric_filters=filters
        )
    assert config.raw_time_series is False
    assert "raw_time_series is off" in caplog.text
    assert ("raw_time_series_interval" in caplog.text) is (interval is not None)
    assert ("runtime_metric_filters" in caplog.text) is (filters is not None)


# With the export on there is nothing to warn about.
def test_time_series_options_do_not_warn_when_export_is_on(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        PrometheusMetricsReportConfig(raw_time_series=True, raw_time_series_interval=15, runtime_metric_filters=['job="r"'])
    assert "raw_time_series is off" not in caplog.text


# Default settings leave the runner target unset and do not emit an ignored-setting warning.
def test_default_report_has_no_runner_filters(caplog: pytest.LogCaptureFixture) -> None:
    assert PrometheusMetricsReportConfig().runtime_metric_filters is None
    assert "raw_time_series is off" not in caplog.text


# A stage partial contains only its own finite samples and links to the complete raw artifact.
def test_br_resource_series_is_sliced_to_stage() -> None:
    series = [
        PrometheusRangeSeries(
            metric={"__name__": "server_queue"}, values=[(100, "8"), (101, "0"), (101.5, "NaN"), (102, "3"), (103, "9")]
        )
    ]
    data = build_resource_time_series(series, _runtime().model_server_metrics, 101, 102)
    assert data is not None and data.num_requests_waiting is not None
    assert [point.value for point in data.num_requests_waiting.series] == [0.0, 3.0]
    assert [point.ts.timestamp() for point in data.num_requests_waiting.series] == [101, 102]
    results = build_results(
        [], server_time_series={"vllm": data}, server_raw_paths={"vllm": "server_prometheus_time_series.json"}
    )
    assert results.observability is not None and results.observability.components is not None
    component = results.observability.components[0]
    assert component.component_label == "vllm"
    assert component.raw_data_path == "server_prometheus_time_series.json"
    assert component.time_series == data


# Two replicas at once cannot be represented as one BR stream; retain their separate raw streams instead.
def test_br_does_not_merge_replicas() -> None:
    series = [
        PrometheusRangeSeries(metric={"__name__": "server:queue", "pod": pod}, values=[(101, "0")]) for pod in ("a", "b")
    ]
    assert build_resource_time_series(series, _runtime().model_server_metrics, 101, 102) is None


# BR counter points retain the original cumulative values, not stage-local deltas.
def test_br_resource_counter_keeps_cumulative_samples() -> None:
    metadata = BaseMetrics(custom_metrics={"prefix_cache_hits": CounterMetric("server:cache_hits")})
    stream = PrometheusRangeSeries(metric={"__name__": "server:cache_hits_total"}, values=[(101, "12"), (102, "15")])
    data = build_resource_time_series([stream], metadata, 101, 102)
    assert data is not None and data.prefix_cache_hits is not None
    assert [point.value for point in data.prefix_cache_hits.series] == [12.0, 15.0]


# Uniqueness is judged inside the stage: a pod replaced between stages leaves one stream per stage, not none.
def test_br_streams_replaced_between_stages_still_map() -> None:
    series = [
        PrometheusRangeSeries(metric={"__name__": "server_queue", "pod": "old"}, values=[(100, "4")]),
        PrometheusRangeSeries(metric={"__name__": "server_queue", "pod": "new"}, values=[(102, "6")]),
    ]
    before = build_resource_time_series(series, _runtime().model_server_metrics, 99, 101)
    after = build_resource_time_series(series, _runtime().model_server_metrics, 101, 103)
    assert before is not None and before.num_requests_waiting is not None
    assert [point.value for point in before.num_requests_waiting.series] == [4.0]
    assert after is not None and after.num_requests_waiting is not None
    assert [point.value for point in after.num_requests_waiting.series] == [6.0]


# An unrelated stream with a usable point should not fill a BR resource field.
def test_br_field_without_matching_stream_is_omitted() -> None:
    stream = PrometheusRangeSeries(metric={"__name__": "unrelated_metric"}, values=[(101, "4")])
    assert build_resource_time_series([stream], _runtime().model_server_metrics, 101, 102) is None


# A matching stream with only an out-of-window point and NaN is omitted.
def test_br_field_without_usable_samples_is_omitted() -> None:
    stream = PrometheusRangeSeries(metric={"__name__": "server_queue"}, values=[(100, "4"), (101, "NaN")])
    assert build_resource_time_series([stream], _runtime().model_server_metrics, 101, 102) is None


# Every observability field is enough on its own: aggregate alone, time_series alone, or raw_data_path alone.
def test_br_component_is_built_from_any_single_observability_field() -> None:
    series = [PrometheusRangeSeries(metric={"__name__": "server_queue"}, values=[(101, "2")])]
    data = build_resource_time_series(series, _runtime().model_server_metrics, 101, 102)
    assert data is not None

    time_series_only = build_results([], server_time_series={"vllm": data})
    assert time_series_only.observability is not None and time_series_only.observability.components is not None
    assert time_series_only.observability.components[0].time_series == data
    assert time_series_only.observability.components[0].raw_data_path is None

    raw_path_only = build_results([], server_raw_paths={"vllm": "server_prometheus_time_series.json"})
    assert raw_path_only.observability is not None and raw_path_only.observability.components is not None
    assert raw_path_only.observability.components[0].raw_data_path == "server_prometheus_time_series.json"
    assert raw_path_only.observability.components[0].time_series is None


# A missing server query does not erase the runner artifact; the step can be overridden.
async def test_failed_server_query_keeps_runner_artifact() -> None:
    report = ReportConfig(
        prometheus=PrometheusMetricsReportConfig(
            summary=False, raw_time_series=True, raw_time_series_interval=2, runtime_metric_filters=['job="runner"']
        )
    )
    gen = ReportGenerator(_client(), Mock(spec=RequestMetricCollector, **{"get_metrics.return_value": []}), Config())
    with (
        patch.object(PrometheusMetricsClient, "wait"),
        patch(HTTP_POST, side_effect=[requests.Timeout(), _response()]) as post,
    ):
        reports = {r.name: r.contents for r in await gen.generate_reports(report, _runtime())}
    assert "server_prometheus_time_series" not in reports
    assert reports["runner_prometheus_time_series"] == []
    assert post.call_args.kwargs["data"]["step"] == 2


# A failed runner HTTP request does not erase a successful server export.
async def test_failed_runner_query_keeps_server_artifact() -> None:
    report = ReportConfig(
        prometheus=PrometheusMetricsReportConfig(summary=False, raw_time_series=True, runtime_metric_filters=['job="r"'])
    )
    sample = {"metric": {"__name__": "server_queue"}, "values": [[104, "1"]]}
    gen = ReportGenerator(_client(), Mock(spec=RequestMetricCollector, **{"get_metrics.return_value": []}), Config())
    with (
        patch.object(PrometheusMetricsClient, "wait"),
        patch(HTTP_POST, side_effect=[_response(sample), requests.Timeout()]),
    ):
        reports = {r.name: r.contents for r in await gen.generate_reports(report, _runtime())}
    assert reports["server_prometheus_time_series"] == [sample]
    assert "runner_prometheus_time_series" not in reports


# An unexpected runner exception leaves neither artifact nor a dangling BR link.
async def test_failed_runner_export_leaves_no_dangling_partial_link() -> None:
    report = ReportConfig(
        prometheus=PrometheusMetricsReportConfig(summary=False, raw_time_series=True, runtime_metric_filters=['job="r"'])
    )
    server_sample = {"metric": {"__name__": "server_queue"}, "values": [[104, "1"]]}
    gen = ReportGenerator(
        _client(),
        Mock(spec=RequestMetricCollector, **{"get_metrics.return_value": [_request_metric()]}),
        Config(server={"type": "vllm", "model_name": "m", "base_url": "http://127.0.0.1:1"}),
    )
    runtime = _runtime_with_stage()
    with (
        patch.object(PrometheusMetricsClient, "wait"),
        patch.object(
            PrometheusMetricsClient, "collect_server_time_series", return_value=[PrometheusRangeSeries(**server_sample)]
        ),
        patch.object(PrometheusMetricsClient, "collect_runner_time_series", side_effect=RuntimeError("boom")),
    ):
        reports = {r.name: r.contents for r in await gen.generate_reports(report, runtime)}
    assert "server_prometheus_time_series" not in reports
    assert "runner_prometheus_time_series" not in reports
    partial = reports["inference-perf.partial.stage_0"]
    assert "observability" not in partial["results"]


# Preserves the existing aggregate report with or without the opt-in; only the opt-in issues range queries.
@pytest.mark.parametrize("enabled", [False, True])
async def test_time_series_opt_in_does_not_change_existing_summary(enabled: bool) -> None:
    report = ReportConfig(
        prometheus=PrometheusMetricsReportConfig(raw_time_series=enabled, runtime_metric_filters=['job="runner"'])
    )
    runner_sample = {"metric": {"__name__": "inference_perf_stage_requests_finished"}, "values": [[104, "3"]]}
    gen = ReportGenerator(_client(), Mock(spec=RequestMetricCollector, **{"get_metrics.return_value": []}), Config())
    with (
        patch.object(PrometheusMetricsClient, "wait") as wait,
        patch.object(PrometheusMetricsClient, "execute_query", return_value=7.0),
        patch(HTTP_POST, side_effect=[_response(), _response(runner_sample)]) as post,
    ):
        reports = {r.name: r.contents for r in await gen.generate_reports(report, _runtime())}
    wait.assert_called_once()
    assert reports["summary_prometheus_metrics"]["successes"]["queue_len"] == {"mean": 7.0}
    assert post.call_count == (2 if enabled else 0)
    if enabled:
        assert reports["server_prometheus_time_series"] == []
        assert reports["runner_prometheus_time_series"] == [runner_sample]
        assert post.call_args.kwargs["data"]["step"] == 15
        runner_query = post.call_args_list[1].kwargs["data"]["query"]
        # Histogram and counter families are queried through every series they expose.
        assert "inference_perf_request_latency_seconds_bucket" in runner_query
        assert "inference_perf_stage_requests_finished" in runner_query
    else:
        assert "server_prometheus_time_series" not in reports
        assert "runner_prometheus_time_series" not in reports


# Without runner filters no runner artifact is written; the server artifact is still exported.
async def test_runner_artifact_requires_filters() -> None:
    report = ReportConfig(prometheus=PrometheusMetricsReportConfig(summary=False, raw_time_series=True))
    sample = {"metric": {"__name__": "server_queue"}, "values": [[104, "1"]]}
    gen = ReportGenerator(_client(), Mock(spec=RequestMetricCollector, **{"get_metrics.return_value": []}), Config())
    with patch.object(PrometheusMetricsClient, "wait"), patch(HTTP_POST, return_value=_response(sample)) as post:
        reports = {r.name: r.contents for r in await gen.generate_reports(report, _runtime())}
    assert reports["server_prometheus_time_series"] == [sample]
    assert "runner_prometheus_time_series" not in reports
    post.assert_called_once()


# A stage report with request metrics pairs the in-window server series with the raw artifact link.
async def test_stage_partial_carries_time_series_and_raw_path() -> None:
    report = ReportConfig(prometheus=PrometheusMetricsReportConfig(summary=False, raw_time_series=True))
    sample = {"metric": {"__name__": "server_queue"}, "values": [[100, "1"], [101, "3"], [104, "9"]]}
    gen = ReportGenerator(
        _client(),
        Mock(spec=RequestMetricCollector, **{"get_metrics.return_value": [_request_metric()]}),
        Config(server={"type": "vllm", "model_name": "m", "base_url": "http://127.0.0.1:1"}),
    )
    with patch.object(PrometheusMetricsClient, "wait"), patch(HTTP_POST, return_value=_response(sample)):
        reports = {r.name: r.contents for r in await gen.generate_reports(report, _runtime_with_stage())}
    partial = reports["inference-perf.partial.stage_0"]
    [component] = partial["results"]["observability"]["components"]
    assert component["component_label"] == "vllm"
    assert component["raw_data_path"] == "server_prometheus_time_series.json"
    series = component["time_series"]["num_requests_waiting"]["series"]
    assert [point["value"] for point in series] == [1.0, 3.0]


# With no aggregate, overlapping replicas or an empty matrix still leave a raw artifact link.
@pytest.mark.parametrize("replicas", [0, 2])
async def test_stage_partial_keeps_raw_link_without_inline_series(replicas: int) -> None:
    report = ReportConfig(prometheus=PrometheusMetricsReportConfig(summary=False, per_stage=False, raw_time_series=True))
    samples = [{"metric": {"__name__": "server_queue", "pod": str(pod)}, "values": [[101, "3"]]} for pod in range(replicas)]
    gen = ReportGenerator(
        _client(),
        Mock(spec=RequestMetricCollector, **{"get_metrics.return_value": [_request_metric()]}),
        Config(server={"type": "vllm", "model_name": "m", "base_url": "http://127.0.0.1:1"}),
    )
    with patch.object(PrometheusMetricsClient, "wait"), patch(HTTP_POST, return_value=_response(*samples)):
        reports = {r.name: r.contents for r in await gen.generate_reports(report, _runtime_with_stage())}
    assert reports["server_prometheus_time_series"] == samples
    [component] = reports["inference-perf.partial.stage_0"]["results"]["observability"]["components"]
    assert component == {"component_label": "vllm", "raw_data_path": "server_prometheus_time_series.json"}


# Requests alone can produce a partial without runtime stage info; the raw link still works.
async def test_stage_partial_without_stage_info_has_no_inline_series() -> None:
    report = ReportConfig(
        request_lifecycle=RequestLifecycleMetricsReportConfig(per_stage=False),
        prometheus=PrometheusMetricsReportConfig(summary=False, raw_time_series=True),
    )
    sample = {"metric": {"__name__": "server_queue"}, "values": [[101, "3"]]}
    gen = ReportGenerator(
        _client(),
        Mock(spec=RequestMetricCollector, **{"get_metrics.return_value": [_request_metric()]}),
        Config(server={"type": "vllm", "model_name": "m", "base_url": "http://127.0.0.1:1"}),
    )
    with patch.object(PrometheusMetricsClient, "wait"), patch(HTTP_POST, return_value=_response(sample)):
        reports = {r.name: r.contents for r in await gen.generate_reports(report, _runtime())}
    [component] = reports["inference-perf.partial.stage_0"]["results"]["observability"]["components"]
    assert component == {"component_label": "vllm", "raw_data_path": "server_prometheus_time_series.json"}


# Without a configured server label, neither inline samples nor raw links form a BR component.
async def test_stage_partial_without_server_label_has_no_component() -> None:
    report = ReportConfig(prometheus=PrometheusMetricsReportConfig(summary=False, raw_time_series=True))
    sample = {"metric": {"__name__": "server_queue"}, "values": [[101, "3"]]}
    gen = ReportGenerator(
        _client(), Mock(spec=RequestMetricCollector, **{"get_metrics.return_value": [_request_metric()]}), Config()
    )
    with patch.object(PrometheusMetricsClient, "wait"), patch(HTTP_POST, return_value=_response(sample)):
        reports = {r.name: r.contents for r in await gen.generate_reports(report, _runtime_with_stage())}
    assert reports["server_prometheus_time_series"] == [sample]
    assert "observability" not in reports["inference-perf.partial.stage_0"]["results"]


# Differently prefixed backends give the partial no single path to link, so raw_data_path is left out.
async def test_stage_partial_omits_raw_path_when_backends_disagree() -> None:
    report = ReportConfig(prometheus=PrometheusMetricsReportConfig(summary=False, raw_time_series=True))
    sample = {"metric": {"__name__": "server_queue"}, "values": [[100, "1"]]}
    config = Config(server={"type": "vllm", "model_name": "m", "base_url": "http://127.0.0.1:1"})
    assert config.storage is not None
    config.storage.local_storage.report_file_prefix = "local/"
    config.storage.google_cloud_storage = GoogleCloudStorageConfig(bucket_name="bucket", report_file_prefix="gcs/")
    gen = ReportGenerator(
        _client(),
        Mock(spec=RequestMetricCollector, **{"get_metrics.return_value": [_request_metric()]}),
        config,
    )
    with patch.object(PrometheusMetricsClient, "wait"), patch(HTTP_POST, return_value=_response(sample)):
        reports = {r.name: r.contents for r in await gen.generate_reports(report, _runtime_with_stage())}
    partial = reports["inference-perf.partial.stage_0"]
    [component] = partial["results"]["observability"]["components"]
    assert "raw_data_path" not in component
    assert component["time_series"]["num_requests_waiting"]["series"]


# One successful request in stage 0, enough for the partial-report path to run.
def _request_metric() -> RequestLifecycleMetric:
    return RequestLifecycleMetric(
        stage_id=0,
        scheduled_time=99.5,
        start_time=100.0,
        end_time=101.0,
        request_data="r",
        info=InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=4))),
        error=None,
    )


# Runtime with one stage spanning Unix seconds 100 to 102, declaring the server queue metric.
def _runtime_with_stage() -> PerfRuntimeParameters:
    return PerfRuntimeParameters(
        100.25,
        5.25,
        BaseMetrics(
            filters=['job="engine"'],
            custom_metrics={"queue_length": GaugeMetric("server:queue")},
        ),
        {
            0: StageRuntimeInfo(
                stage_id=0,
                rate=1.0,
                start_time=100.0,
                end_time=102.0,
                status=StageStatus.COMPLETED,
            )
        },
    )
