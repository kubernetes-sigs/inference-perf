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
"""The batch lifecycle reports of a batch run: one entry per batch, and the totals of each stage and of the run.

A batch gives its lines no timings of their own, so these reports have no request latencies. They say how long each
batch took, whether that was within its completion window, and what became of its lines.
"""

import re
from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

from pydantic import BaseModel

from inference_perf.apis import ErrorResponseInfo
from inference_perf.client.batch.models import Batch, BatchJobRecord, BatchJobResult, batch_job_status
from inference_perf.client.server_metrics.base import StageRuntimeInfo
from inference_perf.config import BatchLifecycleReportConfig
from inference_perf.reportgen.base import make_concise_label, summarize
from inference_perf.utils import ReportFile

_WINDOW_UNIT_SECONDS = {"d": 86400, "h": 3600, "m": 60, "s": 1}
_WINDOW_PART_RE = re.compile(r"(\d+(?:\.\d+)?)([dhms])")
_WINDOW_RE = re.compile(rf"(?:{_WINDOW_PART_RE.pattern})+")


class BatchLines(BaseModel):
    """What became of the input lines of one or more batches."""

    total: int
    succeeded: int
    failed: int
    unanswered: int


class BatchTokens(BaseModel):
    """The tokens the lines that succeeded used, as the server counted them."""

    input: int
    output: int
    # Lines that succeeded without the server reporting their tokens, which input and output leave out.
    lines_without_usage: int


class BatchEntry(BaseModel):
    """One batch: an entry of per_batch_lifecycle_metrics.json."""

    stage_id: int
    # The batch's position in its stage's list of batches.
    batch_index: int
    # The status the batch was last seen in, "not_created" when the run was stopped before it created the batch, or
    # "error" when its job raised, and then what it raised.
    status: str
    error: Optional[ErrorResponseInfo]
    completion_window: str
    # None when it is not known, such as for a batch still running when the run stopped.
    completion_window_met: Optional[bool]
    # From the batch's creation to its completion, on the server's clock, and from the start of the upload to the
    # end of the last download, on the client's. Both only for a batch that completed.
    makespan_sec: Optional[float]
    end_to_end_sec: Optional[float]
    # The makespan's phases, as far as the server timed them. The last only for a batch that completed.
    queue_sec: Optional[float]
    run_sec: Optional[float]
    finalize_sec: Optional[float]
    lines: BatchLines
    tokens: BatchTokens
    # How many lines failed for each reason, with example messages.
    line_failures: dict[str, object]
    # What the server last said of the batch. None for a job that raised or created no batch.
    batch: Optional[Batch]


class BatchWindows(BaseModel):
    """How many batches met their completion window, missed it, or left that unknown."""

    met: int
    missed: int
    unknown: int


class BatchThroughput(BaseModel):
    """What the batches got done per second of benchmark_time_seconds."""

    input_tokens_per_sec: float
    output_tokens_per_sec: float
    total_tokens_per_sec: float
    lines_per_sec: float


class BatchSummary(BaseModel):
    """The batches of a stage, or of the run, together."""

    # The wall-clock time of the batches' stages, added up.
    benchmark_time_seconds: float
    num_batches: int
    batches_by_status: dict[str, int]
    completion_windows: BatchWindows
    # Distributions, each over the batches whose entry has that time. None when none has.
    makespan_sec: Optional[dict[str, float]]
    end_to_end_sec: Optional[dict[str, float]]
    queue_sec: Optional[dict[str, float]]
    run_sec: Optional[dict[str, float]]
    finalize_sec: Optional[dict[str, float]]
    lines: BatchLines
    tokens: BatchTokens
    throughput: BatchThroughput
    line_failures: dict[str, object]


@dataclass(frozen=True)
class _Job:
    record: BatchJobRecord
    entry: BatchEntry


def completion_window_seconds(window: str) -> Optional[float]:
    """The length of a completion window such as "24h" or "1h30m", or None for text that is not a duration."""
    if _WINDOW_RE.fullmatch(window) is None:
        return None
    return sum(float(amount) * _WINDOW_UNIT_SECONDS[unit] for amount, unit in _WINDOW_PART_RE.findall(window))


def _window_met(status: str, makespan_sec: Optional[float], window: str) -> Optional[bool]:
    """Whether a batch in `status` completed within its window, or None when that is not known."""
    if status in ("failed", "expired", "cancelled"):
        return False
    window_sec = completion_window_seconds(window)
    if makespan_sec is None or window_sec is None:
        return None
    return makespan_sec <= window_sec


def _seconds_between(start: Optional[int], end: Optional[int]) -> Optional[float]:
    """The seconds from one of the server's timestamps to a later one, or None when either is missing.

    A server may send 0 or -1 for a time it did not set, and clocks that disagree can put the end before the start.
    """
    if start is None or end is None or start <= 0 or end < start:
        return None
    return float(end - start)


def _results(records: Sequence[BatchJobRecord]) -> list[BatchJobResult]:
    return [record.result for record in records if record.result is not None]


def _lines(records: Sequence[BatchJobRecord]) -> BatchLines:
    results = _results(records)
    total = sum(record.lines for record in records)
    succeeded = sum(result.succeeded for result in results)
    failed = sum(result.failed for result in results)
    # The rest, so the lines of a job that raised count too.
    return BatchLines(total=total, succeeded=succeeded, failed=failed, unanswered=total - succeeded - failed)


def _tokens(records: Sequence[BatchJobRecord]) -> BatchTokens:
    results = _results(records)
    return BatchTokens(
        input=sum(result.input_tokens for result in results),
        output=sum(result.output_tokens for result in results),
        lines_without_usage=sum(result.succeeded_without_usage for result in results),
    )


def _failure_label(error_type: str, message: str) -> str:
    """Group an HTTP failure as the request reports do, and any other by the code the server gave it."""
    return make_concise_label(error_type, message) if error_type.startswith("HTTP Error ") else error_type


def _line_failures(records: Sequence[BatchJobRecord], max_error_messages: int) -> dict[str, object]:
    """How many lines failed under each label, the most first, with at most `max_error_messages` of their messages."""
    counts: Counter[str] = Counter()
    messages: dict[str, list[str]] = {}
    for result in _results(records):
        for failure in result.failures:
            label = _failure_label(failure.error_type, failure.error_msg)
            counts[label] += failure.count
            kept = messages.setdefault(label, [])
            if failure.error_msg not in kept and len(kept) < max_error_messages:
                kept.append(failure.error_msg)
    return {
        label: {"count": count, "messages": [{"message": message} for message in messages[label]]}
        for label, count in counts.most_common()
    }


def _per_second(amount: int, seconds: float) -> float:
    return amount / seconds if seconds > 0 else 0.0


def _throughput(lines: BatchLines, tokens: BatchTokens, seconds: float) -> BatchThroughput:
    return BatchThroughput(
        input_tokens_per_sec=_per_second(tokens.input, seconds),
        output_tokens_per_sec=_per_second(tokens.output, seconds),
        total_tokens_per_sec=_per_second(tokens.input + tokens.output, seconds),
        lines_per_sec=_per_second(lines.succeeded, seconds),
    )


def _entry(stage_id: int, batch_index: int, record: BatchJobRecord, max_error_messages: int) -> BatchEntry:
    status = batch_job_status(record)
    batch: Optional[Batch] = None
    makespan_sec = end_to_end_sec = queue_sec = run_sec = finalize_sec = None
    if record.result is not None and record.result.batch is not None:
        batch = record.result.batch
        queue_sec = _seconds_between(batch.created_at, batch.in_progress_at)
        run_sec = _seconds_between(batch.in_progress_at, batch.finalizing_at)
        if batch.status == "completed":
            finalize_sec = _seconds_between(batch.finalizing_at, batch.completed_at)
            makespan_sec = _seconds_between(batch.created_at, batch.completed_at)
            end_to_end_sec = record.result.finished_at - record.result.submitted_at
    return BatchEntry(
        stage_id=stage_id,
        batch_index=batch_index,
        status=status,
        error=record.error,
        completion_window=record.completion_window,
        completion_window_met=_window_met(status, makespan_sec, record.completion_window),
        makespan_sec=makespan_sec,
        end_to_end_sec=end_to_end_sec,
        queue_sec=queue_sec,
        run_sec=run_sec,
        finalize_sec=finalize_sec,
        lines=_lines([record]),
        tokens=_tokens([record]),
        line_failures=_line_failures([record], max_error_messages),
        batch=batch,
    )


def _distribution(times: Sequence[Optional[float]], percentiles: list[float]) -> Optional[dict[str, float]]:
    """How the times that are known are distributed, or None when none is."""
    return summarize([time for time in times if time is not None], percentiles)


def _summary(jobs: Sequence[_Job], seconds: float, percentiles: list[float], max_error_messages: int) -> BatchSummary:
    """The totals of `jobs`, whose stages took `seconds` together."""
    records = [job.record for job in jobs]
    entries = [job.entry for job in jobs]
    lines = _lines(records)
    tokens = _tokens(records)
    windows = Counter(entry.completion_window_met for entry in entries)
    return BatchSummary(
        benchmark_time_seconds=seconds,
        num_batches=len(jobs),
        batches_by_status=dict(Counter(entry.status for entry in entries)),
        completion_windows=BatchWindows(met=windows[True], missed=windows[False], unknown=windows[None]),
        makespan_sec=_distribution([entry.makespan_sec for entry in entries], percentiles),
        end_to_end_sec=_distribution([entry.end_to_end_sec for entry in entries], percentiles),
        queue_sec=_distribution([entry.queue_sec for entry in entries], percentiles),
        run_sec=_distribution([entry.run_sec for entry in entries], percentiles),
        finalize_sec=_distribution([entry.finalize_sec for entry in entries], percentiles),
        lines=lines,
        tokens=tokens,
        throughput=_throughput(lines, tokens, seconds),
        line_failures=_line_failures(records, max_error_messages),
    )


def batch_lifecycle_reports(
    stages: Mapping[int, StageRuntimeInfo],
    report_config: BatchLifecycleReportConfig,
    percentiles: list[float],
    max_error_messages: int,
) -> list[ReportFile]:
    """The batch reports `report_config` asks for, or none when no stage ran a batch."""
    jobs = {
        stage_id: [
            _Job(record, _entry(stage_id, batch_index, record, max_error_messages))
            for batch_index, record in enumerate(stage.batches)
        ]
        for stage_id, stage in stages.items()
        if stage.batches
    }
    reports: list[ReportFile] = []
    if not jobs:
        return reports
    all_jobs = [job for stage_jobs in jobs.values() for job in stage_jobs]
    # A stage's ends are wall-clock times, so a clock that stepped back can put its end before its start.
    stage_seconds = {stage_id: max(0.0, stages[stage_id].end_time - stages[stage_id].start_time) for stage_id in jobs}
    if report_config.summary:
        summary = _summary(all_jobs, sum(stage_seconds.values()), percentiles, max_error_messages)
        reports.append(ReportFile(name="summary_batch_lifecycle_metrics", contents=summary.model_dump()))
    if report_config.per_stage:
        for stage_id, stage_jobs in jobs.items():
            stage_metadata = {
                "stage_id": stage_id,
                "status": stages[stage_id].status.name,
                "actual_duration": stage_seconds[stage_id],
            }
            # A batch stage has no time window, so only a failed or interrupted one has a stop reason.
            if stages[stage_id].stop_reason is not None:
                stage_metadata["stop_reason"] = stages[stage_id].stop_reason
            stage_summary = _summary(stage_jobs, stage_seconds[stage_id], percentiles, max_error_messages)
            reports.append(
                ReportFile(
                    name=f"stage_{stage_id}_batch_lifecycle_metrics",
                    contents={"stage_metadata": stage_metadata, **stage_summary.model_dump()},
                )
            )
    if report_config.per_batch:
        reports.append(ReportFile(name="per_batch_lifecycle_metrics", contents=[job.entry.model_dump() for job in all_jobs]))
    return reports
