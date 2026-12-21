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
"""Unit tests for the batch lifecycle reports: one entry per batch, and the totals of a stage and of the run."""

from typing import Mapping, Optional
from unittest.mock import Mock

import pytest

from inference_perf.apis import ErrorResponseInfo
from inference_perf.client.batch.models import BatchJobRecord, BatchJobResult
from inference_perf.client.modelserver.metrics import BaseMetrics
from inference_perf.client.server_metrics.base import PerfRuntimeParameters, StageRuntimeInfo, StageStatus
from inference_perf.config import (
    BatchJobConfig,
    BatchLifecycleReportConfig,
    BatchLoadStage,
    Config,
    LoadConfig,
    LoadType,
)
from inference_perf.config.reportgen.config import ReportConfig
from inference_perf.reportgen.base import ReportGenerator
from inference_perf.reportgen.batch.lifecycle import batch_lifecycle_reports, completion_window_seconds

# A job of 10 lines that raised, so nothing is known of its batch.
RAISED = BatchJobRecord(
    completion_window="30m", lines=10, error=ErrorResponseInfo(error_type="ServerDisconnectedError", error_msg="went away")
)


# The record of a job of 10 lines whose batch completed. On the server's clock the batch was created at second 1000,
# in progress from 1010, finalizing from 1090 and completed at 1100; on the client's the job took from 5 to 125. All
# 10 lines succeeded, with 50 input and 20 output tokens. `batch` and `result` replace fields of either.
def _record(
    window: str = "30m", batch: Optional[Mapping[str, object]] = None, result: Optional[Mapping[str, object]] = None
) -> BatchJobRecord:
    batch_fields: dict[str, object] = {
        "id": "batch-0",
        "status": "completed",
        "endpoint": "/v1/completions",
        "input_file_id": "file-0",
        "completion_window": window,
        "created_at": 1000,
        "in_progress_at": 1010,
        "finalizing_at": 1090,
        "completed_at": 1100,
    }
    result_fields: dict[str, object] = {
        "batch": {**batch_fields, **(batch or {})},
        "status_first_seen": {},
        "submitted_at": 5.0,
        "finished_at": 125.0,
        "lines": 10,
        "succeeded": 10,
        "failed": 0,
        "unanswered": 0,
        "input_tokens": 50,
        "output_tokens": 20,
    }
    return BatchJobRecord(
        completion_window=window, lines=10, result=BatchJobResult.model_validate({**result_fields, **(result or {})})
    )


# A completed stage that ran `records` from second 100 to second `end_time`.
def _stage(stage_id: int, *records: BatchJobRecord, end_time: float = 230) -> StageRuntimeInfo:
    return StageRuntimeInfo(
        stage_id=stage_id, rate=0, start_time=100, end_time=end_time, status=StageStatus.COMPLETED, batches=list(records)
    )


# The batch reports of a run of `stages`, by name. A distribution has its median as its only percentile, and each
# failure label keeps one message unless `max_error_messages` says more.
def _reports(
    *stages: StageRuntimeInfo, report_config: Optional[BatchLifecycleReportConfig] = None, max_error_messages: int = 1
) -> dict[str, object]:
    reports = batch_lifecycle_reports(
        {stage.stage_id: stage for stage in stages},
        report_config or BatchLifecycleReportConfig(),
        percentiles=[50],
        max_error_messages=max_error_messages,
    )
    return {report.name: report.contents for report in reports}


# The report called `name` of a run of one stage, 0, that ran `records`.
def _report(name: str, *records: BatchJobRecord) -> dict[str, object]:
    contents = _reports(_stage(0, *records)).get(name)
    assert isinstance(contents, dict)
    return contents


# The per-batch entry of a run of one job.
def _entry(record: BatchJobRecord) -> dict[str, object]:
    entries = _reports(_stage(0, record)).get("per_batch_lifecycle_metrics")
    assert isinstance(entries, list)
    (entry,) = entries
    assert isinstance(entry, dict)
    return entry


# A completed batch's entry: makespan 100 s and its phases from the server's timestamps, 120 s end to end on the
# client's clock, within its 30m window, with its line and token counts and the batch object the server returned.
def test_a_completed_batch_is_reported_in_full() -> None:
    assert _entry(_record()) == {
        "stage_id": 0,
        "batch_index": 0,
        "status": "completed",
        "error": None,
        "completion_window": "30m",
        "completion_window_met": True,
        "makespan_sec": 100.0,
        "end_to_end_sec": 120.0,
        "queue_sec": 10.0,
        "run_sec": 80.0,
        "finalize_sec": 10.0,
        "lines": {"total": 10, "succeeded": 10, "failed": 0, "unanswered": 0},
        "tokens": {"input": 50, "output": 20, "lines_without_usage": 0},
        "line_failures": {},
        "batch": {
            "id": "batch-0",
            "status": "completed",
            "endpoint": "/v1/completions",
            "input_file_id": "file-0",
            "completion_window": "30m",
            "created_at": 1000,
            "in_progress_at": 1010,
            "finalizing_at": 1090,
            "completed_at": 1100,
            "failed_at": None,
            "expired_at": None,
            "expires_at": None,
            "cancelling_at": None,
            "cancelled_at": None,
            "output_file_id": None,
            "error_file_id": None,
            "request_counts": {"total": 0, "completed": 0, "failed": 0},
            "errors": None,
        },
    }


# A job whose server went away has no batch to report: its status is "error", with the error's type and message, no
# times, an unknown window, and all 10 of its lines unanswered.
def test_a_job_that_raised_is_reported_with_its_error() -> None:
    assert _entry(RAISED) == {
        "stage_id": 0,
        "batch_index": 0,
        "status": "error",
        "error": {"error_type": "ServerDisconnectedError", "error_msg": "went away"},
        "completion_window": "30m",
        "completion_window_met": None,
        "makespan_sec": None,
        "end_to_end_sec": None,
        "queue_sec": None,
        "run_sec": None,
        "finalize_sec": None,
        "lines": {"total": 10, "succeeded": 0, "failed": 0, "unanswered": 10},
        "tokens": {"input": 0, "output": 0, "lines_without_usage": 0},
        "line_failures": {},
        "batch": None,
    }


# A job stopped before it created its batch is "not_created", with no batch, no times and an unknown window.
def test_a_job_that_created_no_batch_is_reported_without_one() -> None:
    entry = _entry(_record(result={"batch": None, "succeeded": 0, "unanswered": 10, "input_tokens": 0, "output_tokens": 0}))

    assert (entry["status"], entry["batch"], entry["error"]) == ("not_created", None, None)
    assert (entry["makespan_sec"], entry["end_to_end_sec"], entry["completion_window_met"]) == (None, None, None)


# A batch with a 30m window, 1800 s, meets it when it completes 1800 s after it was created and misses it at 1801 s.
@pytest.mark.parametrize("completed_at, met", [(2800, True), (2801, False)])
def test_a_window_is_met_up_to_its_last_second(completed_at: int, met: bool) -> None:
    assert _entry(_record(batch={"completed_at": completed_at}))["completion_window_met"] is met


# A batch that ended failed, expired or cancelled missed its window, and one still in progress when the run stopped
# waiting for it may yet meet it. None of them has a makespan, a finalize time or an end-to-end time, even if the
# server sent a completed_at.
@pytest.mark.parametrize("status, met", [("failed", False), ("expired", False), ("cancelled", False), ("in_progress", None)])
def test_a_batch_that_did_not_complete_has_no_makespan(status: str, met: Optional[bool]) -> None:
    entry = _entry(_record(batch={"status": status}))

    assert (entry["status"], entry["completion_window_met"]) == (status, met)
    assert (entry["makespan_sec"], entry["finalize_sec"], entry["end_to_end_sec"]) == (None, None, None)


# A server that sends no completed_at leaves a completed batch without a makespan, so whether it met its window is
# unknown. Its end-to-end time is the client's, so it is still 120 s.
def test_a_batch_without_a_completion_time_has_an_unknown_window() -> None:
    entry = _entry(_record(batch={"completed_at": None}))

    assert (entry["makespan_sec"], entry["completion_window_met"], entry["end_to_end_sec"]) == (None, None, 120.0)


# A completed batch whose window, "soon", is not a duration: its makespan is 100 s, and whether it met the window is
# unknown.
def test_a_window_that_is_not_a_duration_is_unknown() -> None:
    entry = _entry(_record(window="soon"))

    assert (entry["makespan_sec"], entry["completion_window_met"]) == (100.0, None)


# A phase the server gave only one end of has no length: without in_progress_at neither queue nor run, and without
# finalizing_at neither run nor finalize.
@pytest.mark.parametrize("missing, phases", [("in_progress_at", (None, None, 10.0)), ("finalizing_at", (10.0, None, None))])
def test_a_phase_with_a_missing_timestamp_is_left_out(missing: str, phases: tuple[Optional[float], ...]) -> None:
    entry = _entry(_record(batch={missing: None}))

    assert (entry["queue_sec"], entry["run_sec"], entry["finalize_sec"]) == phases


# Timestamps that cannot be right give no time instead of a negative or huge one: a batch completed a second before it
# was created, as two servers' clocks can have it, or with a 0 for a time that was never set.
@pytest.mark.parametrize("completed_at", [999, 0])
def test_a_completion_before_the_creation_is_left_out(completed_at: int) -> None:
    entry = _entry(_record(batch={"completed_at": completed_at}))

    assert (entry["makespan_sec"], entry["completion_window_met"], entry["finalize_sec"]) == (None, None, None)


# A batch in progress within the second it was created, as a small one is, queued for 0 seconds.
def test_a_phase_within_one_second_takes_no_time() -> None:
    assert _entry(_record(batch={"in_progress_at": 1000}))["queue_sec"] == 0.0


# A server that sends 0 or -1 for a start it did not record leaves that phase out rather than counting from 1970. The
# first second after that, 1, is a time: with finalizing_at 1090 the batch ran 1089 s.
@pytest.mark.parametrize("in_progress_at, run_sec", [(-1, None), (0, None), (1, 1089.0)])
def test_a_phase_with_no_real_start_is_left_out(in_progress_at: int, run_sec: Optional[float]) -> None:
    assert _entry(_record(batch={"in_progress_at": in_progress_at}))["run_sec"] == run_sec


# Windows as OpenAI ("24h") and llm-d-batch-gateway (any Go duration, such as "1h30m") take them, in seconds, and
# None for text that is not a duration in days, hours, minutes and seconds.
@pytest.mark.parametrize(
    "window, seconds",
    [
        ("24h", 86400.0),
        ("30m", 1800.0),
        ("90s", 90.0),
        ("7d", 604800.0),
        ("1h30m", 5400.0),
        ("1.5h", 5400.0),
        ("", None),
        ("soon", None),
        ("10", None),
        ("5ms", None),
        ("1h 30m", None),
        ("h", None),
    ],
)
def test_a_window_in_seconds(window: str, seconds: Optional[float]) -> None:
    assert completion_window_seconds(window) == seconds


# A run of four jobs of 10 lines: a batch that completed in 100 s (120 s end to end); one that completed in 2000 s
# (2020 s end to end), past its 30m window; one that queued 40 s and ran 50 s, then expired with 4 lines succeeded and 6
# failed; and one that raised. The summary adds up all four over the stage's 130 s. A time's distribution is over the
# batches that have it: two a makespan, a finalize time and an end-to-end time, and three a queue and a run time.
def test_the_summary_adds_up_the_batches() -> None:
    slow = _record(batch={"completed_at": 3000}, result={"finished_at": 2025.0})
    expired = _record(
        batch={"status": "expired", "in_progress_at": 1040, "completed_at": None},
        result={
            "succeeded": 4,
            "failed": 6,
            "input_tokens": 20,
            "output_tokens": 8,
            "succeeded_without_usage": 1,
            "failures": [{"error_type": "batch_expired", "error_msg": "window passed", "count": 6}],
        },
    )

    assert _report("summary_batch_lifecycle_metrics", _record(), slow, expired, RAISED) == {
        "benchmark_time_seconds": 130.0,
        "num_batches": 4,
        "batches_by_status": {"completed": 2, "expired": 1, "error": 1},
        "completion_windows": {"met": 1, "missed": 2, "unknown": 1},
        "makespan_sec": {"mean": 1050.0, "min": 100.0, "max": 2000.0, "median": 1050.0},
        "end_to_end_sec": {"mean": 1070.0, "min": 120.0, "max": 2020.0, "median": 1070.0},
        "queue_sec": {"mean": 20.0, "min": 10.0, "max": 40.0, "median": 10.0},
        "run_sec": {"mean": 70.0, "min": 50.0, "max": 80.0, "median": 80.0},
        "finalize_sec": {"mean": 960.0, "min": 10.0, "max": 1910.0, "median": 960.0},
        "lines": {"total": 40, "succeeded": 24, "failed": 6, "unanswered": 10},
        "tokens": {"input": 120, "output": 48, "lines_without_usage": 1},
        "throughput": {
            "input_tokens_per_sec": 120 / 130,
            "output_tokens_per_sec": 48 / 130,
            "total_tokens_per_sec": 168 / 130,
            "lines_per_sec": 24 / 130,
        },
        "line_failures": {"batch_expired": {"count": 6, "messages": [{"message": "window passed"}]}},
    }


# A run of two stages, of 130 s and 70 s, is added up over both: its 2 batches, and its 20 lines in those 200 s. The
# wait between the stages, which the run does not spend on batches, is left out.
def test_the_summary_covers_every_stage() -> None:
    reports = _reports(_stage(0, _record()), _stage(1, _record(), end_time=170))

    summary = reports["summary_batch_lifecycle_metrics"]
    assert isinstance(summary, dict)
    assert (summary["num_batches"], summary["lines"]["succeeded"]) == (2, 20)
    assert (summary["benchmark_time_seconds"], summary["throughput"]["lines_per_sec"]) == (200.0, 20 / 200)


# A stage that took half a second does 10 lines at 20 a second, and one that took no time at all, or that a clock
# stepping back made look 30 s shorter than nothing, at 0.
@pytest.mark.parametrize("seconds, rate", [(0.5, 20.0), (0.0, 0.0), (-30.0, 0.0)])
def test_the_throughput_of_a_short_stage(seconds: float, rate: float) -> None:
    summary = _reports(_stage(0, _record(), end_time=100 + seconds))["summary_batch_lifecycle_metrics"]

    assert isinstance(summary, dict)
    assert summary["throughput"]["lines_per_sec"] == rate


# The wall clock steps back 30 s during stage 1, which then counts as taking no time: its report says 0 s, and the
# summary's 20 lines took stage 0's 130 s.
def test_a_stage_whose_clock_stepped_back_took_no_time() -> None:
    reports = _reports(_stage(0, _record()), _stage(1, _record(), end_time=70))

    stage_1, summary = reports["stage_1_batch_lifecycle_metrics"], reports["summary_batch_lifecycle_metrics"]
    assert isinstance(stage_1, dict) and isinstance(summary, dict)
    assert stage_1["stage_metadata"]["actual_duration"] == 0.0
    assert (summary["benchmark_time_seconds"], summary["throughput"]["lines_per_sec"]) == (130.0, 20 / 130)


# A run in which no batch completed has no makespan, finalize time or end-to-end time to summarize.
def test_a_run_without_a_completed_batch_has_no_times() -> None:
    summary = _report("summary_batch_lifecycle_metrics", _record(batch={"status": "failed"}))

    assert (summary["makespan_sec"], summary["finalize_sec"], summary["end_to_end_sec"]) == (None, None, None)


# A run whose only job raised knows nothing of its batch, so it has no queue or run time to summarize either.
def test_a_run_without_a_batch_has_no_phases() -> None:
    summary = _report("summary_batch_lifecycle_metrics", RAISED)

    assert (summary["queue_sec"], summary["run_sec"]) == (None, None)


# Failed lines are grouped as request failures are: an HTTP 500 by its status, whatever its message says. A Batch API
# error keeps its own code, even when its message mentions a timeout. The label of the most lines, 2 + 1 of the 500s,
# comes first, and one message is kept per label.
def test_failed_lines_are_grouped_by_label() -> None:
    failures = [
        {"error_type": "batch_expired", "error_msg": "timed out", "count": 1},
        {"error_type": "HTTP Error 500", "error_msg": "worker died", "count": 2},
        {"error_type": "HTTP Error 500", "error_msg": "out of memory", "count": 1},
    ]

    line_failures = _entry(_record(result={"succeeded": 6, "failed": 4, "failures": failures}))["line_failures"]

    assert isinstance(line_failures, dict)
    assert list(line_failures.items()) == [
        ("500 - Internal Server Error", {"count": 3, "messages": [{"message": "worker died"}]}),
        ("batch_expired", {"count": 1, "messages": [{"message": "timed out"}]}),
    ]


# Two batches have 4 and 2 lines refused as "busy", and the second 1 more as "gone". The summary counts the 7 and
# gives both messages once, with room for a third.
def test_the_failures_of_several_batches_are_added_up() -> None:
    busy, gone = {"error_type": "refused", "error_msg": "busy"}, {"error_type": "refused", "error_msg": "gone"}
    first = _record(result={"succeeded": 6, "failed": 4, "failures": [{**busy, "count": 4}]})
    second = _record(result={"succeeded": 7, "failed": 3, "failures": [{**busy, "count": 2}, {**gone, "count": 1}]})

    summary = _reports(_stage(0, first), _stage(1, second), max_error_messages=3)["summary_batch_lifecycle_metrics"]

    assert isinstance(summary, dict)
    assert summary["line_failures"] == {"refused": {"count": 7, "messages": [{"message": "busy"}, {"message": "gone"}]}}


# A run of stage 0 with two jobs and stage 1 with one writes a summary, a report per stage and one per-batch report,
# whose entries name each job's stage and its place in it.
def test_a_run_writes_a_summary_a_report_per_stage_and_an_entry_per_batch() -> None:
    reports = _reports(_stage(0, _record(), RAISED), _stage(1, _record()))

    assert list(reports) == [
        "summary_batch_lifecycle_metrics",
        "stage_0_batch_lifecycle_metrics",
        "stage_1_batch_lifecycle_metrics",
        "per_batch_lifecycle_metrics",
    ]
    entries = reports["per_batch_lifecycle_metrics"]
    assert isinstance(entries, list)
    assert [(entry["stage_id"], entry["batch_index"], entry["status"]) for entry in entries] == [
        (0, 0, "completed"),
        (0, 1, "error"),
        (1, 0, "completed"),
    ]


# The report of a stage opens with the stage's id, status and wall-clock time, 130 s, and goes on as the summary does
# over that stage's jobs.
def test_a_stage_report_opens_with_the_stage() -> None:
    reports = _reports(_stage(0, _record()), _stage(1, RAISED))

    stage_0 = reports["stage_0_batch_lifecycle_metrics"]
    assert isinstance(stage_0, dict)
    assert next(iter(stage_0)) == "stage_metadata"
    assert stage_0.pop("stage_metadata") == {"stage_id": 0, "status": "COMPLETED", "actual_duration": 130.0}
    assert stage_0 == _report("summary_batch_lifecycle_metrics", _record())


# A stage whose batches did not all complete is reported as FAILED, and one cut short by Ctrl-C as INTERRUPTED.
@pytest.mark.parametrize("status, label", [(StageStatus.FAILED, "FAILED"), (StageStatus.INTERRUPTED, "INTERRUPTED")])
def test_a_stage_report_names_how_the_stage_ended(status: StageStatus, label: str) -> None:
    stage = _stage(0, RAISED).model_copy(update={"status": status})

    report = _reports(stage)["stage_0_batch_lifecycle_metrics"]

    assert isinstance(report, dict)
    assert report["stage_metadata"] == {"stage_id": 0, "status": label, "actual_duration": 130.0}


# Each switch of report.batch_lifecycle turns off its own file and leaves the other two.
@pytest.mark.parametrize(
    "report_config, left_out",
    [
        (BatchLifecycleReportConfig(summary=False), "summary_batch_lifecycle_metrics"),
        (BatchLifecycleReportConfig(per_stage=False), "stage_0_batch_lifecycle_metrics"),
        (BatchLifecycleReportConfig(per_batch=False), "per_batch_lifecycle_metrics"),
    ],
)
def test_each_report_can_be_turned_off(report_config: BatchLifecycleReportConfig, left_out: str) -> None:
    every_report = set(_reports(_stage(0, _record())))

    assert every_report - set(_reports(_stage(0, _record()), report_config=report_config)) == {left_out}


# A stage that ran no batch, such as one stopped before it submitted any, has no batch report, and a run of only
# such stages, as any other load type's are, writes none.
def test_a_stage_without_batches_is_not_reported() -> None:
    assert _reports(_stage(0)) == {}
    assert "stage_1_batch_lifecycle_metrics" not in _reports(_stage(0, _record()), _stage(1))


# The report generator writes the batch reports a run asks for, here without the per-batch one, next to its config and
# validation reports, and passes on the percentiles and the message cap of report.request_lifecycle.
async def test_a_batch_run_writes_its_batch_reports() -> None:
    report_config = ReportConfig.model_validate(
        {"request_lifecycle": {"percentiles": [90], "max_error_messages": 1}, "batch_lifecycle": {"per_batch": False}}
    )
    load = LoadConfig(type=LoadType.BATCH, stages=[BatchLoadStage(batches=[BatchJobConfig(batch_size=10)])])
    generator = ReportGenerator(
        metrics_client=None, metrics_collector=Mock(get_metrics=Mock(return_value=[])), config=Config(load=load)
    )
    failures = [{"error_type": "oops", "error_msg": message, "count": 1} for message in ("one", "two")]
    record = _record(result={"succeeded": 8, "failed": 2, "failures": failures})

    reports = await generator.generate_reports(
        report_config,
        PerfRuntimeParameters(start_time=0, duration=1, model_server_metrics=BaseMetrics(), stages={0: _stage(0, record)}),
    )

    assert [report.name for report in reports] == [
        "summary_batch_lifecycle_metrics",
        "stage_0_batch_lifecycle_metrics",
        "config",
        "validation",
    ]
    summary = reports[0].contents
    assert summary["makespan_sec"] == {"mean": 100.0, "min": 100.0, "max": 100.0, "p90": 100.0}
    assert summary["line_failures"] == {"oops": {"count": 2, "messages": [{"message": "one"}]}}


# A batch stage that failed, with stop_reason 'failed' recorded: its stage report's stage_metadata carries
# stop_reason 'failed' after the stage's status.
def test_a_failed_batch_stage_report_carries_its_stop_reason() -> None:
    stage = _stage(0, RAISED).model_copy(update={"status": StageStatus.FAILED, "stop_reason": "failed"})

    report = _reports(stage)["stage_0_batch_lifecycle_metrics"]

    assert isinstance(report, dict)
    assert report["stage_metadata"] == {
        "stage_id": 0,
        "status": "FAILED",
        "actual_duration": 130.0,
        "stop_reason": "failed",
    }
