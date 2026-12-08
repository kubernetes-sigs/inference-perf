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
from unittest.mock import Mock, patch

import pytest
import requests
from pydantic import SecretStr, ValidationError

from inference_perf.client.modelserver.metrics import BaseMetrics, CounterMetric, GaugeMetric
from inference_perf.client.server_metrics.base import PerfRuntimeParameters
from inference_perf.client.server_metrics.prometheus_client.base import PrometheusMetricsClient, PrometheusRangeSeries
from inference_perf.config import Config, PrometheusClientConfig
from inference_perf.config.reportgen.config import PrometheusMetricsReportConfig, ReportConfig
from inference_perf.metrics import RequestMetricCollector
from inference_perf.reportgen.base import ReportGenerator
from inference_perf.reportgen.br.v0_2.adapter import build_resource_time_series, build_results

HTTP_GET = "inference_perf.client.server_metrics.prometheus_client.base.requests.get"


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


# The authenticated range query keeps timestamps, replica labels, zero, full precision and native histogram buckets.
def test_collect_server_series_preserves_raw_samples() -> None:
    first = {"metric": {"__name__": "server:queue", "pod": "a"}, "values": [[100.25, "0"], [101.25, "0.123456789"]]}
    second = {"metric": {"__name__": "server:queue", "pod": "b"}, "values": [[101.25, "NaN"]]}
    third = {
        "metric": {"__name__": "server:latency"},
        "histograms": [[101.25, {"count": "1", "sum": "0.5", "buckets": [[0, "0", "1", "1"]]}]],
    }
    response = _response(first, second, third)
    with patch(HTTP_GET, return_value=response) as get:
        result = _client().collect_server_time_series(_runtime(), step=1)
    assert result is not None
    assert [s.model_dump(mode="json", exclude_unset=True) for s in result] == [first, second, third]
    get.assert_called_once_with(
        "https://example.test/prometheus/api/v1/query_range",
        headers={"Authorization": "Bearer token"},
        params={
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
            "end": 105.5,
            "step": 1,
        },
        verify=False,
        timeout=30,
    )
    response.raise_for_status.assert_called_once_with()


# A valid empty matrix is not a failed request; a runner selector is applied to every declared metric.
def test_runner_uses_only_its_target_labels() -> None:
    with patch(HTTP_GET, return_value=_response()) as get:
        assert _client().collect_runner_time_series(_runtime(), 2, ['job="runner"', 'instance="a:9464"']) == []
    selectors = get.call_args.kwargs["params"]["query"].split(" or on(__name__) ")
    assert 'inference_perf_stage_requests_finished{job="runner",instance="a:9464"}' in selectors
    assert all(selector.endswith('{job="runner",instance="a:9464"}') for selector in selectors)


# No declared server metrics means no request; do not run an unscoped selector on shared Prometheus.
def test_empty_metadata_does_not_query() -> None:
    runtime = PerfRuntimeParameters(100, 5, BaseMetrics(), {})
    with patch(HTTP_GET) as get:
        assert _client().collect_server_time_series(runtime, 1) == []
    get.assert_not_called()


# A failed HTTP request, API error, invalid body or an instant vector is not an empty matrix.
@pytest.mark.parametrize(
    "response",
    [
        b"not json",
        b'{"status":"error","error":"bad query"}',
        b'{"status":"success","data":{"resultType":"vector","result":[]}}',
        b'{"status":"success","data":{"resultType":"matrix","result":[{"metric":{},"values":[[100,0]]}]}}',
        requests.HTTPError("403"),
    ],
)
def test_failed_range_query_is_missing(response: bytes | requests.HTTPError) -> None:
    mock = Mock()
    if isinstance(response, requests.HTTPError):
        mock.raise_for_status.side_effect = response
    else:
        mock.content = response
    with patch(HTTP_GET, return_value=mock):
        assert _client().execute_range_query("up", start=100, end=102, step=1) is None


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


# A stage partial contains only its own samples and links to the complete raw artifact.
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


# Two replicas for the same field cannot be represented as one BR stream; retain their separate raw streams instead.
def test_br_does_not_merge_replicas() -> None:
    series = [
        PrometheusRangeSeries(metric={"__name__": "server:queue", "pod": pod}, values=[(101, "0")]) for pod in ("a", "b")
    ]
    assert build_resource_time_series(series, _runtime().model_server_metrics, 101, 102) is None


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
        patch(HTTP_GET, side_effect=[requests.Timeout(), _response()]) as get,
    ):
        reports = {r.name: r.contents for r in await gen.generate_reports(report, _runtime())}
    assert "server_prometheus_time_series" not in reports
    assert reports["runner_prometheus_time_series"] == []
    assert get.call_args.kwargs["params"]["step"] == 2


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
        patch(HTTP_GET, side_effect=[_response(), _response(runner_sample)]) as get,
    ):
        reports = {r.name: r.contents for r in await gen.generate_reports(report, _runtime())}
    wait.assert_called_once()
    assert reports["summary_prometheus_metrics"]["successes"]["queue_len"] == {"mean": 7.0}
    assert get.call_count == (2 if enabled else 0)
    if enabled:
        assert reports["server_prometheus_time_series"] == []
        assert reports["runner_prometheus_time_series"] == [runner_sample]
        assert get.call_args.kwargs["params"]["step"] == 15
    else:
        assert "server_prometheus_time_series" not in reports
        assert "runner_prometheus_time_series" not in reports
