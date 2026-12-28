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
"""Unit tests for the two report surfaces `generate_reports` only builds behind a guard.

Session rollups run only when a session metrics collector is configured, and the
Prometheus section runs only when `report.prometheus` is set, so neither is reached
by a default request-only run. Both compute numbers that are published rather than
acted on: a bug here does not fail the run, it ships wrong results.

`summarize_sessions` failure accounting and substitution capping are covered in
`test_failure_reporting.py`; what follows is the rest of that function plus
`generate_session_reports` and `generate_prometheus_metrics_report`.
"""

from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import Mock, patch

import pytest

from inference_perf.apis import InferenceInfo, RequestLifecycleMetric, StreamedResponseMetrics
from inference_perf.apis.base import SessionLifecycleMetric
from inference_perf.client.modelserver.metrics import BaseMetrics
from inference_perf.client.modelserver.metrics.counter.base import CounterResult
from inference_perf.client.modelserver.metrics.gauge.base import GaugeResult
from inference_perf.client.modelserver.metrics.histogram.base import HistogramResult
from inference_perf.client.modelserver.tgi_client import TGImodelServerClient
from inference_perf.client.server_metrics.base import (
    ModelServerMetrics,
    PerfRuntimeParameters,
    StageRuntimeInfo,
    StageStatus,
)
from inference_perf.client.server_metrics.prometheus_client.base import PrometheusMetricsClient
from inference_perf.config import APIConfig, APIType
from inference_perf.config.client.modelserver.config import ModelServerType
from inference_perf.config.client.server_metrics.config import PrometheusClientConfig
from inference_perf.config.reportgen.config import (
    PrometheusMetricsReportConfig,
    ReportConfig,
    SessionLifecycleReportConfig,
)
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.reportgen.base import ReportGenerator, summarize_prometheus_metrics
from inference_perf.utils.report_file import ReportFile

PERCENTILES = [50.0, 90.0]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_generator(metrics_client: Optional[Any] = None) -> ReportGenerator:
    """Minimal ReportGenerator with a real ReportConfig (no live clients)."""
    config = Mock()
    config.report = ReportConfig()
    return ReportGenerator(
        metrics_client=metrics_client,
        metrics_collector=Mock(),
        config=config,
    )


def _sess(
    *,
    session_id: str = "s1",
    stage_id: int = 0,
    start_time: float = 0.0,
    end_time: float = 10.0,
    duration_sec: Optional[float] = None,
    num_events: int = 4,
    num_events_completed: int = 4,
    num_events_cancelled: Optional[int] = None,
    success: Optional[bool] = True,
    total_input_tokens: Optional[int] = None,
    total_output_tokens: Optional[int] = None,
) -> SessionLifecycleMetric:
    return SessionLifecycleMetric(
        session_id=session_id,
        stage_id=stage_id,
        file_path=f"{session_id}.json",
        start_time=start_time,
        end_time=end_time,
        duration_sec=end_time - start_time if duration_sec is None else duration_sec,
        num_events=num_events,
        num_events_completed=num_events_completed,
        num_events_cancelled=num_events_cancelled,
        success=success,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
    )


def _runtime(stages: Dict[int, StageRuntimeInfo]) -> PerfRuntimeParameters:
    return PerfRuntimeParameters(
        start_time=0.0,
        duration=10.0,
        model_server_metrics=BaseMetrics(),
        stages=stages,
    )


def _stage_info(
    stage_id: int,
    *,
    status: StageStatus = StageStatus.COMPLETED,
    start_time: float = 0.0,
    end_time: float = 10.0,
    rate: float = 2.0,
    max_stage_duration: Optional[float] = None,
    duration: Optional[float] = None,
    concurrency_level: Optional[int] = None,
) -> StageRuntimeInfo:
    return StageRuntimeInfo(
        stage_id=stage_id,
        rate=rate,
        start_time=start_time,
        end_time=end_time,
        status=status,
        max_stage_duration=max_stage_duration,
        duration=duration,
        concurrency_level=concurrency_level,
    )


def _report_names(reports: List[Any]) -> List[str]:
    return [r.name for r in reports]


# ---------------------------------------------------------------------------
# summarize_sessions: throughput and distribution rollups
# ---------------------------------------------------------------------------


class TestSummarizeSessionsRollups:
    def test_sessions_per_second_spans_first_start_to_last_end(self) -> None:
        """Throughput is sessions over the wall-clock span of the whole set, not over
        the sum or the mean of the individual session durations."""
        gen = _make_generator()
        sessions = [
            _sess(session_id="s1", start_time=0.0, end_time=10.0),
            _sess(session_id="s2", start_time=5.0, end_time=20.0),
        ]

        summary = gen.summarize_sessions(sessions, [], PERCENTILES)

        # span = 20.0 - 0.0, so 2 sessions / 20s.
        assert summary["sessions_per_second"] == pytest.approx(0.1)

    def test_sessions_per_second_counts_completed_sessions_only(self) -> None:
        """It is a completion rate, like requests_per_sec: a truncated session never finished.

        Truncated rows still widen the span (they were running inside the window), but
        counting them as well would turn the metric into a start rate whenever a stage
        cuts sessions off at its deadline.
        """
        gen = _make_generator()
        cut_short = [
            SessionLifecycleMetric(
                session_id=sid,
                stage_id=0,
                file_path=f"{sid}.json",
                start_time=4.0,
                end_time=10.0,
                duration_sec=6.0,
                num_events=4,
                num_events_completed=1,
                truncated=True,
            )
            for sid in ("t1", "t2")
        ]
        sessions = [
            _sess(session_id="s1", start_time=0.0, end_time=4.0),
            _sess(session_id="s2", start_time=1.0, end_time=8.0),
            *cut_short,
        ]

        summary = gen.summarize_sessions(sessions, [], PERCENTILES)

        # 2 completed over the 0..10 span; the 2 truncated rows are not completions.
        assert summary["sessions_per_second"] == pytest.approx(0.2)

    def test_sessions_per_second_is_zero_for_a_zero_length_span(self) -> None:
        """Sessions that all start and end at the same instant must report 0.0 rather
        than raise on the division."""
        gen = _make_generator()
        sessions = [
            _sess(session_id="s1", start_time=3.0, end_time=3.0, duration_sec=0.0),
            _sess(session_id="s2", start_time=3.0, end_time=3.0, duration_sec=0.0),
        ]

        summary = gen.summarize_sessions(sessions, [], PERCENTILES)

        assert summary["sessions_per_second"] == 0.0

    def test_event_totals_sum_across_sessions(self) -> None:
        gen = _make_generator()
        sessions = [
            _sess(session_id="s1", num_events=4, num_events_completed=4, num_events_cancelled=0),
            _sess(session_id="s2", num_events=6, num_events_completed=5, num_events_cancelled=1),
        ]

        summary = gen.summarize_sessions(sessions, [], PERCENTILES)

        assert summary["num_sessions_completed"] == 2
        assert summary["total_events"] == 10
        assert summary["total_events_completed"] == 9
        assert summary["total_events_cancelled"] == 1

    def test_duration_and_event_distributions_are_computed_over_all_sessions(self) -> None:
        gen = _make_generator()
        sessions = [
            _sess(session_id="s1", start_time=0.0, end_time=10.0, num_events=4),
            _sess(session_id="s2", start_time=0.0, end_time=20.0, num_events=6),
        ]

        summary = gen.summarize_sessions(sessions, [], PERCENTILES)

        assert summary["session_duration_sec"]["mean"] == pytest.approx(15.0)
        assert summary["session_duration_sec"]["min"] == pytest.approx(10.0)
        assert summary["session_duration_sec"]["max"] == pytest.approx(20.0)
        assert summary["num_events"]["mean"] == pytest.approx(5.0)
        assert summary["num_events"]["min"] == pytest.approx(4.0)
        assert summary["num_events"]["max"] == pytest.approx(6.0)

    def test_unset_optional_fields_are_skipped_not_counted_as_zero(self) -> None:
        """A session that never recorded cancellations or token totals contributes
        nothing to those rollups. Treating the missing value as 0 would silently
        drag the reported mean down."""
        gen = _make_generator()
        sessions = [
            _sess(session_id="s1", total_input_tokens=100, total_output_tokens=10, num_events_cancelled=2),
            _sess(session_id="s2", total_input_tokens=None, total_output_tokens=None, num_events_cancelled=None),
        ]

        summary = gen.summarize_sessions(sessions, [], PERCENTILES)

        assert summary["total_input_tokens"]["mean"] == pytest.approx(100.0)
        assert summary["total_output_tokens"]["mean"] == pytest.approx(10.0)
        assert summary["num_events_cancelled"]["mean"] == pytest.approx(2.0)

    def test_rollups_are_null_when_no_session_reported_the_field(self) -> None:
        """With the field unset everywhere the rollup is null, which is distinguishable
        in the report from a real measurement of zero."""
        gen = _make_generator()
        sessions = [_sess(session_id="s1"), _sess(session_id="s2")]

        summary = gen.summarize_sessions(sessions, [], PERCENTILES)

        assert summary["num_events_cancelled"] is None
        assert summary["total_input_tokens"] is None
        assert summary["total_output_tokens"] is None
        assert summary["total_events_cancelled"] == 0


# ---------------------------------------------------------------------------
# generate_session_reports: which files get emitted
# ---------------------------------------------------------------------------


class TestGenerateSessionReports:
    def test_no_sessions_emits_no_files(self) -> None:
        gen = _make_generator()

        reports = gen.generate_session_reports([], SessionLifecycleReportConfig(), PERCENTILES, _runtime({}), 100)

        assert reports == []

    def test_each_toggle_controls_its_own_file(self) -> None:
        gen = _make_generator()
        sessions = [_sess(session_id="s1", stage_id=0)]
        runtime = _runtime({0: _stage_info(0)})

        summary_only = gen.generate_session_reports(
            sessions, SessionLifecycleReportConfig(summary=True, per_stage=False, per_session=False), PERCENTILES, runtime, 100
        )
        per_session_only = gen.generate_session_reports(
            sessions, SessionLifecycleReportConfig(summary=False, per_stage=False, per_session=True), PERCENTILES, runtime, 100
        )
        all_on = gen.generate_session_reports(
            sessions, SessionLifecycleReportConfig(summary=True, per_stage=True, per_session=True), PERCENTILES, runtime, 100
        )

        assert _report_names(summary_only) == ["summary_session_lifecycle_metrics"]
        assert _report_names(per_session_only) == ["per_session_lifecycle_metrics"]
        assert _report_names(all_on) == [
            "summary_session_lifecycle_metrics",
            "stage_0_session_lifecycle_metrics",
            "per_session_lifecycle_metrics",
        ]

    def test_per_stage_buckets_sessions_by_stage_id(self) -> None:
        gen = _make_generator()
        sessions = [
            _sess(session_id="s1", stage_id=0),
            _sess(session_id="s2", stage_id=1),
            _sess(session_id="s3", stage_id=1),
        ]
        runtime = _runtime({0: _stage_info(0), 1: _stage_info(1)})

        reports = gen.generate_session_reports(
            sessions, SessionLifecycleReportConfig(summary=False, per_stage=True, per_session=False), PERCENTILES, runtime, 100
        )

        by_name = {r.name: r.contents for r in reports}
        assert by_name["stage_0_session_lifecycle_metrics"]["num_sessions_completed"] == 1
        assert by_name["stage_1_session_lifecycle_metrics"]["num_sessions_completed"] == 2

    def test_stage_metadata_leads_the_report_and_carries_the_run_shape(self) -> None:
        """`stage_metadata` is prepended so the report reads as configuration first,
        measurements second."""
        gen = _make_generator()
        runtime = _runtime(
            {0: _stage_info(0, start_time=1.0, end_time=7.0, rate=2.0, max_stage_duration=30.0, concurrency_level=4)}
        )

        reports = gen.generate_session_reports(
            [_sess(stage_id=0)],
            SessionLifecycleReportConfig(summary=False, per_stage=True, per_session=False),
            PERCENTILES,
            runtime,
            100,
        )

        contents = reports[0].contents
        assert next(iter(contents)) == "stage_metadata"
        assert contents["stage_metadata"] == {
            "stage_id": 0,
            "status": "COMPLETED",
            "max_stage_duration_configured": 30.0,
            # None for a count-bounded stage; set when the stage was bounded by time.
            "duration_configured": None,
            "actual_duration": 6.0,
            "teardown_duration": None,
            "dropped_requests": None,
            "dropped_requests_exact": None,
            "concurrent_sessions": 4,
            "session_rate": 2.0,
        }

    def test_a_dropped_count_that_could_not_be_completed_is_marked_inexact(self) -> None:
        info = _stage_info(0).model_copy(update={"dropped_requests": 12, "dropped_requests_exact": False})

        reports = _make_generator().generate_session_reports(
            [_sess(stage_id=0)],
            SessionLifecycleReportConfig(summary=False, per_stage=True, per_session=False),
            PERCENTILES,
            _runtime({0: info}),
            100,
        )

        metadata = reports[0].contents["stage_metadata"]
        assert (metadata["dropped_requests"], metadata["dropped_requests_exact"]) == (12, False)

    def test_duration_bounded_stage_reports_the_window_it_asked_for(self) -> None:
        """A time-bounded stage reports COMPLETED plus the duration it was given.

        duration_configured next to actual_duration is what tells a reader of the report
        whether the stage ran its full window or ended early because the corpus ran out —
        both of which report COMPLETED.
        """
        gen = _make_generator()
        runtime = _runtime(
            {0: _stage_info(0, start_time=1.0, end_time=7.0, max_stage_duration=30.0, duration=20.0, concurrency_level=4)}
        )

        reports = gen.generate_session_reports(
            [_sess(stage_id=0)],
            SessionLifecycleReportConfig(summary=False, per_stage=True, per_session=False),
            PERCENTILES,
            runtime,
            100,
        )

        metadata = reports[0].contents["stage_metadata"]
        assert metadata["status"] == "COMPLETED"
        assert metadata["duration_configured"] == 20.0
        # Ran 6s of a 20s window: the corpus ran out before the deadline.
        assert metadata["actual_duration"] == 6.0

    def test_a_stage_with_no_runtime_info_reports_measurements_without_metadata(self) -> None:
        gen = _make_generator()

        reports = gen.generate_session_reports(
            [_sess(stage_id=7)],
            SessionLifecycleReportConfig(summary=False, per_stage=True, per_session=False),
            PERCENTILES,
            _runtime({}),
            100,
        )

        assert _report_names(reports) == ["stage_7_session_lifecycle_metrics"]
        assert "stage_metadata" not in reports[0].contents
        assert reports[0].contents["num_sessions_completed"] == 1

    def test_a_concurrency_driven_stage_reports_no_session_rate(self) -> None:
        """rate is 0 for a concurrency-driven stage; the report must say `null` rather
        than claim a measured rate of zero sessions per second."""
        gen = _make_generator()
        runtime = _runtime({0: _stage_info(0, rate=0.0, concurrency_level=8)})

        reports = gen.generate_session_reports(
            [_sess(stage_id=0)],
            SessionLifecycleReportConfig(summary=False, per_stage=True, per_session=False),
            PERCENTILES,
            runtime,
            100,
        )

        assert reports[0].contents["stage_metadata"]["session_rate"] is None
        assert reports[0].contents["stage_metadata"]["concurrent_sessions"] == 8

    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            (StageStatus.COMPLETED, "COMPLETED"),
            (StageStatus.TIMED_OUT, "TIMED_OUT"),
            (StageStatus.INTERRUPTED, "INTERRUPTED"),
            (StageStatus.FAILED, "FAILED"),
            # Neither terminal state should be published as a success.
            (StageStatus.RUNNING, "FAILED"),
            (StageStatus.SKIPPED, "FAILED"),
        ],
    )
    def test_stage_status_label(self, status: StageStatus, expected: str) -> None:
        """The status label mirrors the StageStatus recorded at termination (see
        load_generator.py)."""
        gen = _make_generator()
        runtime = _runtime({0: _stage_info(0, status=status, start_time=0.0, end_time=10.0, max_stage_duration=30.0)})

        reports = gen.generate_session_reports(
            [_sess(stage_id=0)],
            SessionLifecycleReportConfig(summary=False, per_stage=True, per_session=False),
            PERCENTILES,
            runtime,
            100,
        )

        assert reports[0].contents["stage_metadata"]["status"] == expected

    def test_per_session_report_carries_one_record_per_session(self) -> None:
        gen = _make_generator()
        sessions = [_sess(session_id="s1"), _sess(session_id="s2")]

        reports = gen.generate_session_reports(
            sessions,
            SessionLifecycleReportConfig(summary=False, per_stage=False, per_session=True),
            PERCENTILES,
            _runtime({}),
            100,
        )

        records = reports[0].contents
        assert [r["session_id"] for r in records] == ["s1", "s2"]

    def test_stranded_sessions_are_reported_even_if_none_completed(self) -> None:
        """A stage whose max_stage_duration fires before any session finishes has no
        SessionLifecycleMetric at all; the stranded counts must still be surfaced."""
        gen = _make_generator()
        runtime = _runtime(
            {
                0: StageRuntimeInfo(
                    stage_id=0,
                    rate=2.0,
                    start_time=0.0,
                    end_time=30.0,
                    status=StageStatus.FAILED,
                    max_stage_duration=30.0,
                    sessions_not_completed_active=3,
                    sessions_not_completed_pending=5,
                )
            }
        )

        reports = gen.generate_session_reports([], SessionLifecycleReportConfig(), PERCENTILES, runtime, 100)

        assert reports != []
        by_name = {r.name: r.contents for r in reports}
        summary = by_name["summary_session_lifecycle_metrics"]
        assert summary["num_sessions_not_completed_active"] == 3
        assert summary["num_sessions_not_completed_pending"] == 5
        assert summary["num_sessions_not_completed"] == 8

    def test_per_stage_reports_a_stage_with_zero_completed_sessions(self) -> None:
        """Stage 1 timed out with nothing completed while stage 0 finished normally;
        bucketing session_metrics by stage_id must not drop stage 1's report."""
        gen = _make_generator()
        sessions = [_sess(session_id="s1", stage_id=0)]
        runtime = _runtime(
            {
                0: _stage_info(0),
                1: StageRuntimeInfo(
                    stage_id=1,
                    rate=2.0,
                    start_time=0.0,
                    end_time=30.0,
                    status=StageStatus.FAILED,
                    max_stage_duration=30.0,
                    sessions_not_completed_active=1,
                    sessions_not_completed_pending=2,
                ),
            }
        )

        reports = gen.generate_session_reports(
            sessions, SessionLifecycleReportConfig(summary=False, per_stage=True, per_session=False), PERCENTILES, runtime, 100
        )

        by_name = {r.name: r.contents for r in reports}
        assert "stage_1_session_lifecycle_metrics" in by_name
        assert by_name["stage_1_session_lifecycle_metrics"]["num_sessions_not_completed"] == 3


# ---------------------------------------------------------------------------
# generate_prometheus_metrics_report
# ---------------------------------------------------------------------------


def _prometheus_client() -> PrometheusMetricsClient:
    return PrometheusMetricsClient(PrometheusClientConfig(url="http://localhost:9090"))


def _server_metrics() -> ModelServerMetrics:
    return ModelServerMetrics(
        requests=CounterResult(total=12.0, per_second=1.2),
        prompt_tokens=CounterResult(avg=100.0, per_second=120.0),
        output_tokens=CounterResult(avg=8.0, per_second=9.6),
        queue_length=GaugeResult(avg=3.0),
        request_latency=HistogramResult(avg=0.5, median=0.4, p90=0.9, p99=1.1),
        prefix_cache_hits=CounterResult(total=25.0),
        prefix_cache_queries=CounterResult(total=100.0),
    )


class TestGeneratePrometheusMetricsReport:
    def test_no_metrics_client_emits_nothing(self, caplog: pytest.LogCaptureFixture) -> None:
        gen = _make_generator(metrics_client=None)

        reports = gen.generate_prometheus_metrics_report(_runtime({}), PrometheusMetricsReportConfig())

        assert reports == []
        assert "Prometheus Metrics Client is not configured" in caplog.text

    def test_a_non_prometheus_metrics_client_emits_nothing(self) -> None:
        """The section is Prometheus-specific; another client must be skipped rather
        than duck-typed into the Prometheus query path."""
        gen = _make_generator(metrics_client=Mock())

        reports = gen.generate_prometheus_metrics_report(_runtime({}), PrometheusMetricsReportConfig())

        assert reports == []

    def test_summary_report_waits_for_scrape_then_maps_the_collected_metrics(self) -> None:
        """`wait` covers the final scrape interval; without it the last stage's metrics
        are missing from the summary the report publishes."""
        client = _prometheus_client()
        gen = _make_generator(metrics_client=client)

        with (
            patch.object(PrometheusMetricsClient, "wait") as wait,
            patch.object(PrometheusMetricsClient, "collect_metrics_summary", return_value=_server_metrics()),
        ):
            reports = gen.generate_prometheus_metrics_report(
                _runtime({}), PrometheusMetricsReportConfig(summary=True, per_stage=False)
            )

        wait.assert_called_once()
        assert _report_names(reports) == ["summary_prometheus_metrics"]
        successes = reports[0].contents["successes"]
        assert successes["count"] == 12.0
        assert successes["rate"] == pytest.approx(1.2)
        assert successes["prompt_len"] == {"mean": 100.0, "rate": 120.0}
        assert successes["queue_len"] == {"mean": 3.0}
        assert successes["request_latency"] == {"mean": 0.5, "median": 0.4, "p90": 0.9, "p99": 1.1}
        # 25 hits over 100 queries, reported as a percentage.
        assert successes["prefix_cache_hit_percent"]["mean"] == pytest.approx(25.0)

    # 0 cache queries means no hit rate can be computed; must report null, not 0.0%.
    def test_cache_hit_percent_is_null_when_nothing_queried_the_cache(self) -> None:
        client = _prometheus_client()
        gen = _make_generator(metrics_client=client)
        metrics = ModelServerMetrics(
            prefix_cache_hits=CounterResult(total=0.0),
            prefix_cache_queries=CounterResult(total=0.0),
        )

        with (
            patch.object(PrometheusMetricsClient, "wait"),
            patch.object(PrometheusMetricsClient, "collect_metrics_summary", return_value=metrics),
        ):
            reports = gen.generate_prometheus_metrics_report(
                _runtime({}), PrometheusMetricsReportConfig(summary=True, per_stage=False)
            )

        assert reports[0].contents["successes"]["prefix_cache_hit_percent"]["mean"] is None

    def test_per_stage_emits_one_report_per_configured_stage(self) -> None:
        client = _prometheus_client()
        gen = _make_generator(metrics_client=client)
        runtime = _runtime({0: _stage_info(0), 1: _stage_info(1)})

        with (
            patch.object(PrometheusMetricsClient, "wait"),
            patch.object(PrometheusMetricsClient, "collect_metrics_for_stage", return_value=_server_metrics()) as collect,
        ):
            reports = gen.generate_prometheus_metrics_report(
                runtime, PrometheusMetricsReportConfig(summary=False, per_stage=True)
            )

        assert _report_names(reports) == ["stage_0_prometheus_metrics", "stage_1_prometheus_metrics"]
        assert [call.args[1] for call in collect.call_args_list] == [0, 1]

    def test_a_stage_with_no_collected_metrics_is_skipped_not_reported_as_zeros(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A failed collection must drop the stage's report. Emitting the default
        all-zero summary instead would publish an unmeasured stage as a measured one."""
        client = _prometheus_client()
        gen = _make_generator(metrics_client=client)
        runtime = _runtime({0: _stage_info(0), 1: _stage_info(1)})

        def collect(runtime_parameters: PerfRuntimeParameters, stage_id: int) -> Optional[ModelServerMetrics]:
            return _server_metrics() if stage_id == 0 else None

        with (
            patch.object(PrometheusMetricsClient, "wait"),
            patch.object(PrometheusMetricsClient, "collect_metrics_for_stage", side_effect=collect),
        ):
            reports = gen.generate_prometheus_metrics_report(
                runtime, PrometheusMetricsReportConfig(summary=False, per_stage=True)
            )

        assert _report_names(reports) == ["stage_0_prometheus_metrics"]
        assert "No metrics collected for Stage 1" in caplog.text

    def test_no_summary_metrics_emits_no_summary_report(self, caplog: pytest.LogCaptureFixture) -> None:
        client = _prometheus_client()
        gen = _make_generator(metrics_client=client)

        with (
            patch.object(PrometheusMetricsClient, "wait"),
            patch.object(PrometheusMetricsClient, "collect_metrics_summary", return_value=None),
        ):
            reports = gen.generate_prometheus_metrics_report(
                _runtime({}), PrometheusMetricsReportConfig(summary=True, per_stage=False)
            )

        assert reports == []
        assert "no metrics collected by metrics client" in caplog.text


class TestSummarizePrometheusMetricsMissing:
    def test_missing_fields_are_reported_as_null_not_zero(self) -> None:
        """Regression for #822: a failed query must be missing in the report, not a real-looking 0."""
        summary = summarize_prometheus_metrics(
            ModelServerMetrics(
                requests=CounterResult(total=None, avg=None, per_second=None),
                queue_length=GaugeResult(avg=None, median=None, p90=None, p99=None),
                request_latency=HistogramResult(avg=0.5, median=0.4, p90=0.9, p99=1.1),
            )
        ).model_dump()["successes"]

        assert summary["count"] is None
        assert summary["rate"] is None
        assert summary["queue_len"] == {"mean": None}
        # Healthy fields keep their values.
        assert summary["request_latency"] == {"mean": 0.5, "median": 0.4, "p90": 0.9, "p99": 1.1}

    # A missing hit/query count must not render as 0%.
    def test_missing_cache_counts_yield_null_hit_percent(self) -> None:
        """A missing hit/query count must not render as 0%."""
        summary = summarize_prometheus_metrics(
            ModelServerMetrics(
                prefix_cache_hits=CounterResult(total=None, avg=None, per_second=None),
                prefix_cache_queries=CounterResult(total=100.0),
            )
        ).model_dump()["successes"]

        assert summary["prefix_cache_hit_percent"] == {"mean": None}

    # Zero queries produce null hit percent.
    def test_zero_cache_queries_yields_null_hit_percent(self) -> None:
        summary = summarize_prometheus_metrics(
            ModelServerMetrics(
                prefix_cache_hits=CounterResult(total=0.0),
                prefix_cache_queries=CounterResult(total=0.0),
                external_prefix_cache_hits=CounterResult(total=0.0),
                external_prefix_cache_queries=CounterResult(total=0.0),
                mm_cache_hits=CounterResult(total=0.0),
                mm_cache_queries=CounterResult(total=0.0),
            )
        ).model_dump()["successes"]

        assert summary["prefix_cache_hit_percent"] == {"mean": None}
        assert summary["external_prefix_cache_hit_percent"] == {"mean": None}
        assert summary["mm_cache_hit_percent"] == {"mean": None}

    # When queries > 0 and hits == 0, hit percent should be 0.0%, not null.
    def test_zero_cache_hits_with_positive_queries_yields_zero_hit_percent(self) -> None:
        summary = summarize_prometheus_metrics(
            ModelServerMetrics(
                prefix_cache_hits=CounterResult(total=0.0),
                prefix_cache_queries=CounterResult(total=50.0),
            )
        ).model_dump()["successes"]

        assert summary["prefix_cache_hit_percent"] == {"mean": 0.0}

    def test_partially_missing_quantile_reports_null_value(self) -> None:
        """One failed quantile reports that value as null while the rest of the metric stays."""
        summary = summarize_prometheus_metrics(
            ModelServerMetrics(
                request_latency=HistogramResult(avg=0.5, median=None, p90=0.9, p99=1.1),
            )
        ).model_dump()["successes"]

        assert summary["request_latency"] == {"mean": 0.5, "median": None, "p90": 0.9, "p99": 1.1}


class TestUndeclaredServerMetricsInReport:
    """TGI declares neither time_to_first_token nor inter_token_latency, so neither is ever queried (#1086)."""

    # TGI's six declared metrics, every query returning 0.0 -> the report's successes dict.
    def _tgi_successes(self) -> Dict[str, object]:
        """The summary report's successes for TGI's own metadata, with every query measuring 0.0."""
        with (
            patch("inference_perf.client.modelserver.openai_client.CustomTokenizer"),
            patch("inference_perf.client.modelserver.openai_client.openAIModelServerClient.wait_until_ready"),
        ):
            server = TGImodelServerClient(
                metrics_collector=Mock(),
                api_config=APIConfig(type=APIType.Completion),
                uri="http://localhost:8000",
                model_name="m",
                tokenizer_config=None,
                max_tcp_connections=1,
                additional_filters=[],
            )
        runtime = _runtime({})
        runtime.model_server_metrics = server.get_prometheus_metric_metadata()

        with (
            patch.object(PrometheusMetricsClient, "wait"),
            patch.object(PrometheusMetricsClient, "execute_query", return_value=0.0),
        ):
            [report] = _make_generator(metrics_client=_prometheus_client()).generate_prometheus_metrics_report(
                runtime, PrometheusMetricsReportConfig(summary=True, per_stage=False)
            )
        successes: Dict[str, object] = report.contents["successes"]
        return successes

    # TGI never declares time_to_first_token -> {"mean": None, "median": None, "p90": None, "p99": None}.
    def test_metrics_the_engine_does_not_declare_are_null(self) -> None:
        successes = self._tgi_successes()

        missing = {"mean": None, "median": None, "p90": None, "p99": None}
        assert successes["time_to_first_token"] == missing
        assert successes["inter_token_latency"] == missing
        assert successes["kv_cache_usage_percentage"] == missing
        assert successes["num_requests_running"] == {"mean": None}
        assert successes["num_preemptions_total"] == {"mean": None}
        assert successes["request_success_count"] is None

    # No field given, e.g. iteration_tokens -> every one of its values is None, for all fields.
    def test_every_field_defaults_to_missing(self) -> None:
        metrics = ModelServerMetrics()
        assert [name for name in ModelServerMetrics.model_fields if not getattr(metrics, name).is_missing()] == []

    # TGI declares request_latency and its queries return 0.0 -> mean, median, p90 and p99 are 0.0.
    def test_a_measured_zero_stays_zero(self) -> None:
        successes = self._tgi_successes()

        zero = {"mean": 0.0, "median": 0.0, "p90": 0.0, "p99": 0.0}
        assert successes["count"] == 0.0
        assert successes["prompt_len"] == {"mean": 0.0, "rate": 0.0}
        assert successes["queue_len"] == {"mean": 0.0}
        assert successes["request_latency"] == zero
        assert successes["time_per_output_token"] == zero


# ---------------------------------------------------------------------------
# The stage's Prometheus summary in the BR0.2 partial (#799)
# ---------------------------------------------------------------------------


def _partial_generator(server: Optional[ModelServerType]) -> ReportGenerator:
    request = RequestLifecycleMetric(
        stage_id=0,
        scheduled_time=1.0,
        start_time=1.0,
        end_time=2.0,
        request_data="{}",
        response_data="ok",
        info=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=10)),
            response_metrics=StreamedResponseMetrics(response_chunks=[], output_tokens=2, output_token_times=[1.5, 1.9]),
        ),
        error=None,
    )
    collector = Mock()
    collector.get_metrics.return_value = [request]
    config = Mock()
    config.tokenizer = None
    config.server = Mock(type=server) if server else None
    config.model_dump.return_value = {}
    return ReportGenerator(metrics_client=_prometheus_client(), metrics_collector=collector, config=config)


async def _stage_0_partial(gen: ReportGenerator, per_stage: bool) -> Tuple[ReportFile, int]:
    report_config = ReportConfig(prometheus=PrometheusMetricsReportConfig(summary=False, per_stage=per_stage))
    with (
        patch.object(PrometheusMetricsClient, "wait"),
        patch.object(PrometheusMetricsClient, "collect_metrics_for_stage", return_value=_server_metrics()) as collect,
    ):
        reports = await gen.generate_reports(report_config, _runtime({0: _stage_info(0)}))
    partial = next(r for r in reports if r.name == "inference-perf.partial.stage_0")
    return partial, collect.call_count


class TestPrometheusComponentInPartial:
    async def test_per_stage_metrics_fill_the_component(self) -> None:
        partial, _ = await _stage_0_partial(_partial_generator(ModelServerType.VLLM), per_stage=True)

        [component] = partial.contents["results"]["observability"]["components"]
        assert component["component_label"] == "vllm"
        assert component["aggregate"]["waiting_requests"]["mean"] == 3.0

    async def test_the_label_follows_the_server_type(self) -> None:
        partial, _ = await _stage_0_partial(_partial_generator(ModelServerType.SGLANG), per_stage=True)

        assert [c["component_label"] for c in partial.contents["results"]["observability"]["components"]] == ["sglang"]

    async def test_no_component_without_per_stage_metrics(self) -> None:
        partial, collections = await _stage_0_partial(_partial_generator(ModelServerType.VLLM), per_stage=False)

        assert collections == 0
        assert "observability" not in partial.contents["results"]

    async def test_no_component_without_a_server_type(self) -> None:
        partial, _ = await _stage_0_partial(_partial_generator(None), per_stage=True)

        assert "observability" not in partial.contents["results"]

    async def test_a_later_call_without_per_stage_has_no_component(self) -> None:
        gen = _partial_generator(ModelServerType.VLLM)
        await _stage_0_partial(gen, per_stage=True)

        partial, _ = await _stage_0_partial(gen, per_stage=False)

        assert "observability" not in partial.contents["results"]

    async def test_a_failed_collection_leaves_no_component(self) -> None:
        """Stage 1's query raises after stage 0's was collected: the native Prometheus
        files are dropped, so stage 0's partial must not carry the component either."""
        gen = _partial_generator(ModelServerType.VLLM)
        report_config = ReportConfig(prometheus=PrometheusMetricsReportConfig(summary=False, per_stage=True))
        with (
            patch.object(PrometheusMetricsClient, "wait"),
            patch.object(
                PrometheusMetricsClient, "collect_metrics_for_stage", side_effect=[_server_metrics(), RuntimeError("boom")]
            ),
        ):
            reports = await gen.generate_reports(report_config, _runtime({0: _stage_info(0), 1: _stage_info(1)}))

        assert not any("prometheus" in r.name for r in reports)
        partial = next(r for r in reports if r.name == "inference-perf.partial.stage_0")
        assert "observability" not in partial.contents["results"]


class TestDropRateInPartial:
    async def _drop_rate(self, dropped: int, exact: bool) -> object:
        stage = _stage_info(0).model_copy(update={"dropped_requests": dropped, "dropped_requests_exact": exact})
        gen = _partial_generator(ModelServerType.VLLM)
        report_config = ReportConfig(prometheus=PrometheusMetricsReportConfig(summary=False, per_stage=False))
        with patch.object(PrometheusMetricsClient, "wait"):
            reports = await gen.generate_reports(report_config, _runtime({0: stage}))
        partial = next(r.contents for r in reports if r.name == "inference-perf.partial.stage_0")
        drop_rate: object = partial["results"].get("observability", {}).get("drop_rate")
        return drop_rate

    async def test_an_exact_count_fills_drop_rate(self) -> None:
        assert await self._drop_rate(dropped=3, exact=True) == {"units": "percent", "mean": 75.0}

    async def test_a_lower_bound_leaves_drop_rate_out(self) -> None:
        assert await self._drop_rate(dropped=3, exact=False) is None
