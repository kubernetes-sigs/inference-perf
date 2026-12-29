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
"""Each stage records why it ended, and its per-stage report says so.

The load generator works out a stage's stop reason once, when the stage ends,
the same reason inference_perf_stage_stops_total counts it under, and keeps it
on StageRuntimeInfo with the readings of the stop condition that held. The
stage's report writes them as stop_reason, met_at and values_when_met.
"""

import json
import math
import pathlib
from typing import Dict, Optional, Tuple, Union
from unittest.mock import Mock

import pytest

from inference_perf.apis import InferenceInfo, RequestLifecycleMetric
from inference_perf.apis.base import SessionLifecycleMetric
from inference_perf.client.modelserver import MockModelServerClient
from inference_perf.client.modelserver.metrics import BaseMetrics
from inference_perf.client.server_metrics.base import PerfRuntimeParameters, StageRuntimeInfo, StageStatus
from inference_perf.config import (
    APIConfig,
    APIType,
    Config,
    DataConfig,
    DataGenType,
    LoadConfig,
    LoadType,
    NamedStopCondition,
    StandardLoadStage,
    TraceConfig,
    TraceFormat,
)
from inference_perf.config.loadgen.config import TraceSessionReplayLoadStage
from inference_perf.config import SessionLifecycleReportConfig
from inference_perf.config.reportgen.config import ReportConfig
from inference_perf.datagen import BaseGenerator, MockDataGenerator
from inference_perf.loadgen.load_generator import LoadGenerator
from inference_perf.metrics.session_collector import SessionMetricsCollector
from inference_perf.metrics.request_collector.local import LocalRequestMetricCollector
from inference_perf.metrics.request_collector.multiprocess import MultiprocessRequestMetricCollector
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.reportgen.base import ReportGenerator, _with_stage_stop

from test_run_session_stage_duration import FailingSessionGenerator
from test_stage_reporting import _InstantSessionGenerator, _StuckSessionGenerator


# Runs load_config against the mock server with datagen, the way main.py wires the collector
# and the load generator, and returns the generator with its stages' runtime info and the
# collector holding the request metrics.
async def _run(
    load_config: LoadConfig, datagen: BaseGenerator, *, timeout: Optional[float] = None, mock_latency: float = 0.01
) -> Tuple[LoadGenerator, Union[LocalRequestMetricCollector, MultiprocessRequestMetricCollector]]:
    sessions = SessionMetricsCollector()
    loadgen = LoadGenerator(datagen, load_config, sessions)
    collector: Union[LocalRequestMetricCollector, MultiprocessRequestMetricCollector] = (
        LocalRequestMetricCollector() if load_config.num_workers == 0 else MultiprocessRequestMetricCollector()
    )
    collector.add_observer(loadgen.observe_result)
    client = MockModelServerClient(collector, APIConfig(type=APIType.Completion), timeout=timeout, mock_latency=mock_latency)
    try:
        if load_config.num_workers == 0:
            await loadgen.run(client)
        else:
            async with collector.start():
                await loadgen.run(client)
    finally:
        await loadgen.stop()
    return loadgen, collector


# A mock-data generator for Completion requests.
def _mock_datagen() -> MockDataGenerator:
    return MockDataGenerator(APIConfig(type=APIType.Completion), DataConfig(type=DataGenType.Mock), None)


# The reports the run would write, by name, for the stages and metrics the load generator and collector hold.
async def _reports(
    loadgen: LoadGenerator,
    collector: Union[LocalRequestMetricCollector, MultiprocessRequestMetricCollector],
    load_config: LoadConfig,
) -> Dict[str, Dict[str, object]]:
    config = Config(load=load_config)
    generator = ReportGenerator(
        metrics_client=None,
        metrics_collector=Mock(get_metrics=Mock(return_value=collector.get_metrics())),
        config=config,
    )
    generator.session_metrics_collector = loadgen.session_metrics_collector
    runtime = PerfRuntimeParameters(
        start_time=0.0, duration=1.0, model_server_metrics=BaseMetrics(), stages=loadgen.stage_runtime_info
    )
    reports: Dict[str, Dict[str, object]] = {}
    for report in await generator.generate_reports(ReportConfig(), runtime):
        contents = report.get_contents()
        if isinstance(contents, dict):
            reports[report.name] = contents
    return reports


# The stop fields at the front of a stage report: stop_reason, and met_at and values_when_met when present.
def _stop_fields(report: Dict[str, object]) -> Dict[str, object]:
    return {key: report[key] for key in ("stop_reason", "met_at", "values_when_met") if key in report}


# In process (num_workers 0) at rate 50 with every request timing out, under duration 10, 'errors >= 5' named
# error_limit ends the stage: the stage records stop_reason 'error_limit' and the errors reading, and its report
# starts with stop_reason, met_at and values_when_met {'errors': 5.0}.
@pytest.mark.timeout(60)
async def test_in_process_stage_report_names_the_rule_that_held() -> None:
    stage = StandardLoadStage(
        rate=50, duration=10, stop_conditions=[NamedStopCondition(name="error_limit", condition="errors >= 5")]
    )
    load_config = LoadConfig(type=LoadType.CONSTANT, stages=[stage], num_workers=0, worker_max_concurrency=4)
    loadgen, collector = await _run(load_config, _mock_datagen(), timeout=0.001)
    info = loadgen.stage_runtime_info[0]
    assert info.stop_reason == "error_limit"
    assert info.stop_condition_values_when_met == {"errors": 5.0}
    report = (await _reports(loadgen, collector, load_config))["stage_0_lifecycle_metrics"]
    assert list(report)[:3] == ["stop_reason", "met_at", "values_when_met"]
    assert report["stop_reason"] == "error_limit"
    assert report["met_at"] == info.stop_condition_met_at
    assert report["values_when_met"] == {"errors": 5.0}


# Multiprocess, two workers at rate 20 for up to 10s with every request timing out: 'count_over_sent(error, 0, 5)
# >= 5' named first_five_failed ends the stage, and the stage and its report record it with its reading.
@pytest.mark.timeout(90)
async def test_multiprocess_stage_report_names_the_rule_that_held() -> None:
    stage = StandardLoadStage(
        rate=20,
        duration=10,
        stop_conditions=[NamedStopCondition(name="first_five_failed", condition="count_over_sent(error, 0, 5) >= 5")],
    )
    load_config = LoadConfig(
        type=LoadType.CONSTANT,
        interval=0.1,
        stages=[stage],
        num_workers=2,
        worker_max_concurrency=4,
        stage_teardown_grace_seconds=10.0,
    )
    loadgen, collector = await _run(load_config, _mock_datagen(), timeout=0.001)
    info = loadgen.stage_runtime_info[0]
    assert info.stop_reason == "first_five_failed"
    assert info.stop_condition_met_at is not None
    report = (await _reports(loadgen, collector, load_config))["stage_0_lifecycle_metrics"]
    assert report["stop_reason"] == "first_five_failed"
    assert report["met_at"] == info.stop_condition_met_at
    values = report["values_when_met"]
    assert isinstance(values, dict)
    assert set(values) == set(info.stop_condition_values_when_met) != set()


# A single measured stop_condition '(t >= 10) | (errors >= 5)' that holds is reported as stop_reason
# 'stop_condition', in process and with a worker.
@pytest.mark.timeout(90)
@pytest.mark.parametrize("num_workers", [0, 1], ids=["in-process", "multiprocess"])
async def test_single_stop_condition_is_reported_as_stop_condition(num_workers: int) -> None:
    stage = StandardLoadStage(rate=20, stop_condition="(t >= 10) | (errors >= 5)")
    load_config = LoadConfig(
        type=LoadType.CONSTANT, stages=[stage], num_workers=num_workers, stage_teardown_grace_seconds=10.0
    )
    loadgen, collector = await _run(load_config, _mock_datagen(), timeout=0.001)
    assert loadgen.stage_runtime_info[0].stop_reason == "stop_condition"
    report = (await _reports(loadgen, collector, load_config))["stage_0_lifecycle_metrics"]
    assert report["stop_reason"] == "stop_condition"
    values = report["values_when_met"]
    assert isinstance(values, dict) and "errors" in values


# rate 4 for 1s against a server that answers every request runs to its deadline, in process and with a worker:
# the stage and its report say stop_reason 'duration', with no met_at or values_when_met.
@pytest.mark.timeout(90)
@pytest.mark.parametrize("num_workers", [0, 1], ids=["in-process", "multiprocess"])
async def test_stage_run_to_its_duration_reports_duration(num_workers: int) -> None:
    load_config = LoadConfig(type=LoadType.CONSTANT, stages=[StandardLoadStage(rate=4, duration=1)], num_workers=num_workers)
    loadgen, collector = await _run(load_config, _mock_datagen())
    assert loadgen.stage_runtime_info[0].stop_reason == "duration"
    report = (await _reports(loadgen, collector, load_config))["stage_0_lifecycle_metrics"]
    assert _stop_fields(report) == {"stop_reason": "duration"}
    assert list(report)[0] == "stop_reason"


# A concurrent stage of 4 requests that finishes them ended on its request count, so it has no stop reason
# and its report has none of the stop fields.
@pytest.mark.timeout(60)
async def test_concurrent_stage_that_finishes_its_requests_has_no_stop_reason() -> None:
    from inference_perf.config import ConcurrentLoadStage

    # rate and duration filled in the way main.py fills them before the run starts
    stage = ConcurrentLoadStage(concurrency_level=2, num_requests=4, rate=4, duration=1)
    load_config = LoadConfig(type=LoadType.CONCURRENT, stages=[stage], num_workers=1)
    loadgen, collector = await _run(load_config, _mock_datagen())
    assert loadgen.stage_runtime_info[0].stop_reason is None
    report = (await _reports(loadgen, collector, load_config))["stage_0_lifecycle_metrics"]
    assert _stop_fields(report) == {}


# 2000 requests at 2 in flight, 50ms each, take 50s. 't >= 1' ends the concurrent stage first, so the stage and its
# report say stop_reason 'duration', with no met_at or values_when_met.
@pytest.mark.timeout(60)
async def test_concurrent_stage_ended_by_its_time_bound_reports_duration() -> None:
    from inference_perf.config import ConcurrentLoadStage

    # rate and duration filled in the way main.py fills them; the stage does not end on this duration
    stage = ConcurrentLoadStage(concurrency_level=2, num_requests=2000, stop_condition="t >= 1", rate=2000, duration=1)
    load_config = LoadConfig(type=LoadType.CONCURRENT, stages=[stage], num_workers=1, stage_teardown_grace_seconds=10.0)
    loadgen, collector = await _run(load_config, _mock_datagen(), mock_latency=0.05)
    assert loadgen.stage_runtime_info[0].stop_reason == "duration"
    report = (await _reports(loadgen, collector, load_config))["stage_0_lifecycle_metrics"]
    assert _stop_fields(report) == {"stop_reason": "duration"}


# One completed session in the given stage.
def _session(stage_id: int) -> SessionLifecycleMetric:
    return SessionLifecycleMetric(
        session_id="s1",
        stage_id=stage_id,
        file_path="s1.json",
        start_time=0.0,
        end_time=1.0,
        duration_sec=1.0,
        num_events=1,
        num_events_completed=1,
        success=True,
    )


# The stage_metadata of stage 0's session report for the given runtime info, with one completed session.
# The instant session generators record placeholder session metrics, so the report is built from a
# real SessionLifecycleMetric here.
async def _session_stage_metadata(info: StageRuntimeInfo) -> Dict[str, object]:
    generator = ReportGenerator(
        metrics_client=None, metrics_collector=Mock(get_metrics=Mock(return_value=[])), config=Config()
    )
    reports = generator.generate_session_reports(
        [_session(stage_id=0)],
        SessionLifecycleReportConfig(summary=False, per_stage=True, per_session=False),
        [50, 90],
        PerfRuntimeParameters(start_time=0.0, duration=1.0, model_server_metrics=BaseMetrics(), stages={0: info}),
        100,
    )
    metadata: Dict[str, object] = reports[0].contents["stage_metadata"]
    return metadata


# One session that never completes, in a session stage with duration 1: the stage waits on it until its
# deadline, so its session report's stage_metadata says stop_reason 'duration'.
@pytest.mark.timeout(60)
async def test_session_stage_report_says_duration() -> None:
    load_config = LoadConfig(
        type=LoadType.TRACE_SESSION_REPLAY,
        interval=0,
        stages=[TraceSessionReplayLoadStage(concurrent_sessions=1, duration=1)],
        num_workers=1,
        stage_teardown_grace_seconds=0.1,
    )
    loadgen, collector = await _run(load_config, _StuckSessionGenerator(1))
    assert loadgen.stage_runtime_info[0].stop_reason == "duration"
    metadata = await _session_stage_metadata(loadgen.stage_runtime_info[0])
    assert metadata["stop_reason"] == "duration"


# 3 instant sessions in a session stage with duration 30: the corpus runs out long before the deadline, so
# the stage has no stop reason and its session report's stage_metadata has no stop_reason.
@pytest.mark.timeout(60)
async def test_session_stage_that_runs_out_of_corpus_has_no_stop_reason() -> None:
    load_config = LoadConfig(
        type=LoadType.TRACE_SESSION_REPLAY,
        interval=0,
        stages=[TraceSessionReplayLoadStage(concurrent_sessions=1, duration=30)],
        num_workers=1,
    )
    loadgen, collector = await _run(load_config, _InstantSessionGenerator(3))
    assert loadgen.stage_runtime_info[0].stop_reason is None
    metadata = await _session_stage_metadata(loadgen.stage_runtime_info[0])
    assert "stop_reason" not in metadata
    assert "met_at" not in metadata


# A session stage stopped by a stop condition records stop_reason, met_at, and values_when_met
# through run_session_stage and carries them into the session report's stage_metadata.
@pytest.mark.timeout(60)
async def test_session_stage_report_records_latched_stop_condition() -> None:
    load_config = LoadConfig(
        type=LoadType.TRACE_SESSION_REPLAY,
        interval=0,
        stages=[
            TraceSessionReplayLoadStage(
                concurrent_sessions=4,
                stop_condition="(t >= 30) | (errors >= 1)",
            )
        ],
        num_workers=1,
        stage_teardown_grace_seconds=0.1,
    )
    datagen = FailingSessionGenerator(num_sessions=10, fail_on={"s1"})
    sessions = SessionMetricsCollector()
    loadgen = LoadGenerator(datagen, load_config, sessions)
    datagen.loadgen = loadgen
    collector = MultiprocessRequestMetricCollector()
    collector.add_observer(loadgen.observe_result)
    client = MockModelServerClient(collector, APIConfig(type=APIType.Completion), mock_latency=0.01)
    try:
        async with collector.start():
            await loadgen.run(client)
    finally:
        await loadgen.stop()
    info = loadgen.stage_runtime_info[0]
    assert info.stop_reason == "stop_condition"
    assert info.stop_condition_met_at is not None
    assert info.stop_condition_values_when_met["errors"] == 1.0
    metadata = await _session_stage_metadata(info)
    assert metadata["stop_reason"] == "stop_condition"
    assert metadata["met_at"] == info.stop_condition_met_at
    assert isinstance(metadata["values_when_met"], dict)
    assert metadata["values_when_met"]["errors"] == 1.0


# A count-bounded session stage (duration=None) finishes its sessions naturally, so stop_reason stays None
# rather than being misreported as "duration".
@pytest.mark.timeout(60)
async def test_count_bounded_session_stage_has_no_stop_reason() -> None:
    load_config = LoadConfig(
        type=LoadType.TRACE_SESSION_REPLAY,
        interval=0,
        stages=[TraceSessionReplayLoadStage(concurrent_sessions=1, num_sessions=2)],
        num_workers=1,
    )
    loadgen, _ = await _run(load_config, _InstantSessionGenerator(5))
    info = loadgen.stage_runtime_info[0]
    assert info.stop_reason is None
    metadata = await _session_stage_metadata(info)
    assert "stop_reason" not in metadata
    assert "met_at" not in metadata


# A trace_replay stage with duration 30 and a two-request trace ends when the trace does, in process and with
# a worker, so it has no stop reason and its report has none of the stop fields.
@pytest.mark.timeout(60)
@pytest.mark.parametrize("num_workers", [0, 1], ids=["in-process", "multiprocess"])
async def test_trace_replay_stage_has_no_stop_reason(tmp_path: pathlib.Path, num_workers: int) -> None:
    trace_file = tmp_path / "trace.csv"
    trace_file.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n2024-01-01 00:00:00.000000,10,5\n2024-01-01 00:00:00.050000,10,5\n"
    )
    load_config = LoadConfig(
        type=LoadType.TRACE_REPLAY,
        interval=0,
        trace=TraceConfig(file=str(trace_file), format=TraceFormat.AZURE_PUBLIC_DATASET),
        stages=[StandardLoadStage(rate=0, duration=30)],
        num_workers=num_workers,
        stage_teardown_grace_seconds=5.0,
    )
    loadgen, collector = await _run(load_config, _mock_datagen())
    assert loadgen.stage_runtime_info[0].stop_reason is None
    # Mock data carries no trace, so a worker sends nothing and the stage may have no request report.
    report = (await _reports(loadgen, collector, load_config)).get("stage_0_lifecycle_metrics")
    if report is not None:
        assert _stop_fields(report) == {}


# What a run recorded about stage 0: a 3s window, COMPLETED unless told otherwise, and the stop fields given.
def _stage_info(status: StageStatus = StageStatus.COMPLETED, **stop: object) -> StageRuntimeInfo:
    return StageRuntimeInfo(stage_id=0, rate=2.0, start_time=0.0, end_time=3.0, status=status, **stop)


# One successful request in stage 0.
def _request_metric() -> RequestLifecycleMetric:
    return RequestLifecycleMetric(
        stage_id=0,
        scheduled_time=0.0,
        start_time=0.0,
        end_time=0.5,
        request_data="prompt",
        info=InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=10))),
        error=None,
    )


# Generates the default report set for one constant stage with the given runtime info and returns stage 0's.
async def _stage_report(info: StageRuntimeInfo) -> Dict[str, object]:
    config = Config(load=LoadConfig(type=LoadType.CONSTANT, stages=[StandardLoadStage(rate=2, duration=3)]))
    generator = ReportGenerator(
        metrics_client=None, metrics_collector=Mock(get_metrics=Mock(return_value=[_request_metric()])), config=config
    )
    runtime = PerfRuntimeParameters(start_time=0.0, duration=3.0, model_server_metrics=BaseMetrics(), stages={0: info})
    report = next(
        r.get_contents()
        for r in await generator.generate_reports(ReportConfig(), runtime)
        if r.name == "stage_0_lifecycle_metrics"
    )
    assert isinstance(report, dict)
    return report


# A stage that failed is reported under stop_reason 'failed', with no met_at.
async def test_failed_stage_report_says_failed() -> None:
    report = await _stage_report(_stage_info(StageStatus.FAILED, stop_reason="failed"))
    assert _stop_fields(report) == {"stop_reason": "failed"}


# A stage ended by a stop condition reports its reason, the second it held at and the readings, in that order,
# ahead of the summary's own fields.
async def test_stage_report_carries_met_at_and_values_when_met() -> None:
    info = _stage_info(
        stop_reason="ttft_slo_breach",
        stop_condition_met_at=31.5,
        stop_condition_met_by="ttft_slo_breach",
        stop_condition_values_when_met={"quantile_over_time(0.99, ttft[30s])": 2.4},
    )
    report = await _stage_report(info)
    assert list(report)[:4] == ["stop_reason", "met_at", "values_when_met", "benchmark_time_seconds"]
    assert _stop_fields(report) == {
        "stop_reason": "ttft_slo_breach",
        "met_at": 31.5,
        "values_when_met": {"quantile_over_time(0.99, ttft[30s])": 2.4},
    }


# A stage with no stop reason leaves the report as it was: no stop fields, starting at benchmark_time_seconds.
async def test_stage_without_stop_reason_keeps_the_report_shape() -> None:
    report = await _stage_report(_stage_info())
    assert _stop_fields(report) == {}
    assert list(report)[0] == "benchmark_time_seconds"


# The run summary is not a stage report, so it never carries the stop fields.
async def test_summary_report_has_no_stop_fields() -> None:
    config = Config(load=LoadConfig(type=LoadType.CONSTANT, stages=[StandardLoadStage(rate=2, duration=3)]))
    generator = ReportGenerator(
        metrics_client=None, metrics_collector=Mock(get_metrics=Mock(return_value=[_request_metric()])), config=config
    )
    runtime = PerfRuntimeParameters(
        start_time=0.0, duration=3.0, model_server_metrics=BaseMetrics(), stages={0: _stage_info(stop_reason="duration")}
    )
    reports = {r.name: r.get_contents() for r in await generator.generate_reports(ReportConfig(), runtime)}
    assert _stop_fields(reports["summary_lifecycle_metrics"]) == {}


# Rejects the NaN, Infinity and -Infinity tokens that json.dumps writes for non-finite floats, as jq and
# JSON.parse do.
def _reject_constant(token: str) -> object:
    raise ValueError(f"not valid JSON: {token}")


# The JSON text of a report, parsed back strictly: a bare NaN token fails the parse.
def _strict_json(report: object) -> object:
    return json.loads(json.dumps(report), parse_constant=_reject_constant)


# In process at rate 50 with every request timing out, under duration 10: '(errors >= 5) | (avg_over_last(ttft, 100) > 2)'
# named mixed holds on errors at 5 failures, while avg_over_last(ttft, 100) has seen fewer than 100 and reads NaN.
# The report keeps errors 5.0 and writes the missing reading as null, and its JSON parses strictly.
@pytest.mark.timeout(60)
async def test_reading_without_data_is_written_as_null() -> None:
    stage = StandardLoadStage(
        rate=50,
        duration=10,
        stop_conditions=[NamedStopCondition(name="mixed", condition="(errors >= 5) | (avg_over_last(ttft, 100) > 2)")],
    )
    load_config = LoadConfig(type=LoadType.CONSTANT, stages=[stage], num_workers=0, worker_max_concurrency=4)
    loadgen, collector = await _run(load_config, _mock_datagen(), timeout=0.001)
    info = loadgen.stage_runtime_info[0]
    assert info.stop_reason == "mixed"
    assert math.isnan(info.stop_condition_values_when_met["avg_over_last(ttft, 100)"])
    report = (await _reports(loadgen, collector, load_config))["stage_0_lifecycle_metrics"]
    assert report["values_when_met"] == {"avg_over_last(ttft, 100)": None, "errors": 5.0}
    _strict_json(report)


# A stage whose stop condition held with avg_over_last(ttft, 100) still NaN and errors 5.0: its request report
# writes the NaN reading as null and keeps 5.0.
async def test_stage_report_writes_a_nan_reading_as_null() -> None:
    info = _stage_info(
        stop_reason="mixed",
        stop_condition_met_at=0.08,
        stop_condition_met_by="mixed",
        stop_condition_values_when_met={"avg_over_last(ttft, 100)": math.nan, "errors": 5.0},
    )
    report = await _stage_report(info)
    assert report["values_when_met"] == {"avg_over_last(ttft, 100)": None, "errors": 5.0}
    _strict_json(report)


# A session stage whose stop condition held at stage second 1.5 with quantile 2.4: its session report's
# stage_metadata carries stop_reason, met_at 1.5 and values_when_met.
async def test_session_stage_report_carries_met_at_and_values_when_met() -> None:
    info = _stage_info(
        stop_reason="stop_condition",
        stop_condition_met_at=1.5,
        stop_condition_met_by="stop_condition",
        stop_condition_values_when_met={"quantile_over_time(0.99, ttft[30s])": 2.4},
    )
    metadata = await _session_stage_metadata(info)
    assert metadata["stop_reason"] == "stop_condition"
    assert metadata["met_at"] == 1.5
    assert metadata["values_when_met"] == {"quantile_over_time(0.99, ttft[30s])": 2.4}


# The same session stage with an infinite reading: its session report's stage_metadata writes it as null.
async def test_session_stage_report_writes_a_non_finite_reading_as_null() -> None:
    info = _stage_info(
        stop_reason="stop_condition",
        stop_condition_met_at=1.5,
        stop_condition_met_by="stop_condition",
        stop_condition_values_when_met={"avg_over_last(ttft, 100)": math.inf, "errors": 5.0},
    )
    metadata = await _session_stage_metadata(info)
    assert metadata["values_when_met"] == {"avg_over_last(ttft, 100)": None, "errors": 5.0}
    _strict_json(metadata)


# A stage report whose stage has no runtime info, or whose contents are a list rather than a dict, is returned
# unchanged: [1] stays [1].
def test_stage_stop_leaves_a_report_without_stage_info_alone() -> None:
    contents: Dict[str, object] = {"benchmark_time_seconds": 3.0}
    assert _with_stage_stop(contents, None) is contents
    info = _stage_info(stop_reason="duration")
    assert _with_stage_stop([1], info) == [1]
