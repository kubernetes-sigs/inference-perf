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
"""Unit tests for running one batch job end to end against an in-process fake of /v1/files and /v1/batches."""

import asyncio
import json
import logging
from typing import Optional

import aiohttp
import pytest
from fake_batch_server import FakeBatchServer, Upload

from inference_perf.apis import ErrorResponseInfo
from inference_perf.client.batch.client import BatchAPIError, BatchClient
from inference_perf.client.batch.job import run_batch_job
from inference_perf.client.batch.jsonl import BatchInput
from inference_perf.client.batch.models import (
    Batch,
    BatchJobRecord,
    BatchJobResult,
    BatchLineFailure,
    batch_job_status,
)

HEADERS = {"Authorization": "Bearer test-key"}
# Four completion lines, s0-b0-0 to s0-b0-3, for the job to upload.
BATCH_INPUT = BatchInput(
    endpoint="/v1/completions",
    custom_ids=[f"s0-b0-{i}" for i in range(4)],
    content=b"".join(f'{{"custom_id": "s0-b0-{i}"}}\n'.encode() for i in range(4)),
)


# One line of an output or error file: the answer to custom_id, with an HTTP status or an error code.
def _line(custom_id: str, status_code: Optional[int] = None, error_code: Optional[str] = None) -> bytes:
    response = {"status_code": status_code, "body": {}} if status_code is not None else None
    error = {"code": error_code, "message": error_code} if error_code is not None else None
    return json.dumps({"custom_id": custom_id, "response": response, "error": error}).encode() + b"\n"


# The four lines are answered as: s0-b0-0 200 and s0-b0-1 400 in the output file, s0-b0-2 batch_expired in
# the error file, and s0-b0-3 nowhere. The output file also answers "other-0", which the input does not hold.
# The job uploads the input as s0-b0.jsonl, creates the batch with window 30m and metadata {"stage": "0"},
# sees in_progress at clock 11 and completed at clock 12, and counts 1 succeeded, 2 failed and 1 unanswered,
# from clock 10 before the upload to clock 13 after the downloads.
async def test_a_completed_job_counts_each_line_by_its_answer() -> None:
    files = {
        "file-out": _line("s0-b0-0", status_code=200) + _line("s0-b0-1", status_code=400) + _line("other-0", status_code=200),
        "file-err": _line("s0-b0-2", error_code="batch_expired"),
    }
    states: list[dict[str, object]] = [
        {"status": "in_progress"},
        {"status": "completed", "output_file_id": "file-out", "error_file_id": "file-err"},
    ]
    clock = iter([10.0, 11.0, 12.0, 13.0]).__next__
    async with FakeBatchServer(states, files=files) as server, aiohttp.ClientSession() as session:
        client = BatchClient(session, server.base_url, HEADERS, clock=clock)
        result = await asyncio.wait_for(
            run_batch_job(
                client,
                BATCH_INPUT,
                filename="s0-b0.jsonl",
                completion_window="30m",
                metadata={"stage": "0"},
                poll_interval_sec=0,
                should_stop=lambda: False,
            ),
            timeout=5,
        )

    assert server.uploads == [Upload(purpose="batch", filename="s0-b0.jsonl", content=BATCH_INPUT.content)]
    assert server.creates == [
        {"input_file_id": "file-2", "endpoint": "/v1/completions", "completion_window": "30m", "metadata": {"stage": "0"}}
    ]
    assert result.batch is not None and result.batch.status == "completed"
    assert result.status_first_seen == {"in_progress": 11.0, "completed": 12.0}
    assert (result.submitted_at, result.finished_at) == (10.0, 13.0)
    assert (result.lines, result.succeeded, result.failed, result.unanswered) == (4, 1, 2, 1)


# A job whose should_stop already answers true when its file has uploaded creates no batch: the server sees one
# upload and no create, the result has no batch, and all 4 lines are unanswered, from clock 10 to clock 11.
async def test_a_job_stopped_while_uploading_creates_no_batch() -> None:
    clock = iter([10.0, 11.0]).__next__
    async with FakeBatchServer(poll_states=[]) as server, aiohttp.ClientSession() as session:
        client = BatchClient(session, server.base_url, HEADERS, clock=clock)
        result = await asyncio.wait_for(
            run_batch_job(
                client,
                BATCH_INPUT,
                filename="s0-b0.jsonl",
                completion_window="24h",
                metadata={},
                poll_interval_sec=0,
                should_stop=lambda: True,
            ),
            timeout=5,
        )

    assert (len(server.uploads), server.creates, server.polls) == (1, [], 0)
    assert result.batch is None
    assert (result.status_first_seen, result.submitted_at, result.finished_at) == ({}, 10.0, 11.0)
    assert (result.lines, result.succeeded, result.failed, result.unanswered) == (4, 0, 0, 4)


# A job whose should_stop answers false when the batch is created and true at the first poll stops waiting with
# the batch still in_progress and no output to count: all 4 lines are unanswered, and the job finishes at clock 12,
# after that poll at 11.
async def test_a_job_stopped_after_its_first_poll_leaves_every_line_unanswered() -> None:
    states: list[dict[str, object]] = [{"status": "in_progress"}, {"status": "completed"}]
    clock = iter([10.0, 11.0, 12.0]).__next__
    answers = iter([False, True])
    async with FakeBatchServer(states) as server, aiohttp.ClientSession() as session:
        client = BatchClient(session, server.base_url, HEADERS, clock=clock)
        result = await asyncio.wait_for(
            run_batch_job(
                client,
                BATCH_INPUT,
                filename="s0-b0.jsonl",
                completion_window="24h",
                metadata={},
                poll_interval_sec=0,
                should_stop=lambda: next(answers),
            ),
            timeout=5,
        )

    assert result.batch is not None
    assert (result.batch.status, len(server.creates), server.polls) == ("in_progress", 1, 1)
    assert result.finished_at == 12.0
    assert (result.lines, result.succeeded, result.failed, result.unanswered) == (4, 0, 0, 4)


# The job's batch is created as batch-0 and its first poll then fails with a 500. The id was already logged with
# the job's file name, s0-b0.jsonl, so a batch whose job fails can still be found on the server.
async def test_the_batch_id_is_logged_when_the_batch_is_created(caplog: pytest.LogCaptureFixture) -> None:
    async with FakeBatchServer(poll_states=[]) as server, aiohttp.ClientSession() as session:
        client = BatchClient(session, server.base_url, HEADERS)
        with (
            caplog.at_level(logging.INFO, logger="inference_perf.client.batch.job"),
            pytest.raises(BatchAPIError, match="500"),
        ):
            await asyncio.wait_for(
                run_batch_job(
                    client,
                    BATCH_INPUT,
                    filename="s0-b0.jsonl",
                    completion_window="24h",
                    metadata={},
                    poll_interval_sec=0,
                    should_stop=lambda: False,
                ),
                timeout=5,
            )

    assert any("batch-0" in record.message and "s0-b0.jsonl" in record.message for record in caplog.records)


# One line of an output or error file that answers custom_id with any JSON `response` and `error`, such as
# {"status_code": 200, "body": {"usage": {"prompt_tokens": 5}}} and None.
def _answer(custom_id: str, response: Optional[dict[str, object]], error: Optional[dict[str, object]] = None) -> bytes:
    return json.dumps({"custom_id": custom_id, "response": response, "error": error}).encode() + b"\n"


# The result of a job of BATCH_INPUT's four lines whose batch completes with `output` as its output file.
async def _completed_job(output: bytes) -> BatchJobResult:
    states: list[dict[str, object]] = [{"status": "completed", "output_file_id": "file-out"}]
    async with FakeBatchServer(states, files={"file-out": output}) as server, aiohttp.ClientSession() as session:
        return await asyncio.wait_for(
            run_batch_job(
                BatchClient(session, server.base_url, HEADERS),
                BATCH_INPUT,
                filename="s0-b0.jsonl",
                completion_window="24h",
                metadata={},
                poll_interval_sec=0,
                should_stop=lambda: False,
            ),
            timeout=5,
        )


# Two lines are answered 200 with usage of 5 prompt and 7 completion tokens, and 3 and 2; a third 200 with no usage,
# and the fourth 400 with usage of 100 and 100. The job adds up 8 input and 9 output tokens, leaving out the 400's,
# and counts 1 answered line that reported no usage.
async def test_a_job_adds_up_the_tokens_of_the_lines_that_succeeded() -> None:
    result = await _completed_job(
        _answer("s0-b0-0", {"status_code": 200, "body": {"usage": {"prompt_tokens": 5, "completion_tokens": 7}}})
        + _answer("s0-b0-1", {"status_code": 200, "body": {"usage": {"prompt_tokens": 3, "completion_tokens": 2}}})
        + _answer("s0-b0-2", {"status_code": 200, "body": {}})
        + _answer("s0-b0-3", {"status_code": 400, "body": {"usage": {"prompt_tokens": 100, "completion_tokens": 100}}})
    )

    assert (result.input_tokens, result.output_tokens, result.succeeded_without_usage) == (8, 9, 1)


# An answer that reports one of the two counts, as an embeddings answer reports 5 prompt tokens and a missing or null
# completion count, adds that count and 0 for the other, and is not counted as a line without usage.
@pytest.mark.parametrize(
    "usage, tokens",
    [
        ({"prompt_tokens": 5}, (5, 0)),
        ({"prompt_tokens": 5, "completion_tokens": None}, (5, 0)),
        ({"completion_tokens": 4}, (0, 4)),
    ],
)
async def test_an_answer_that_reports_one_token_count(usage: dict[str, object], tokens: tuple[int, int]) -> None:
    result = await _completed_job(_answer("s0-b0-0", {"status_code": 200, "body": {"usage": usage}}))

    assert (result.input_tokens, result.output_tokens) == tokens
    assert result.succeeded_without_usage == 0


# A line answered 200 whose usage says nothing about tokens: no body, usage null, not an object, with a count that
# is not a number, or with no counts in it. The line succeeded, adds no tokens and counts as one without usage.
@pytest.mark.parametrize(
    "body",
    [None, {"usage": None}, {"usage": "n/a"}, {"usage": {"prompt_tokens": "many"}}, {"usage": {"total_time": 1}}],
)
async def test_an_answer_without_token_counts_is_counted(body: Optional[dict[str, object]]) -> None:
    result = await _completed_job(_answer("s0-b0-0", {"status_code": 200, "body": body}))

    assert result.succeeded == 1
    assert (result.input_tokens, result.output_tokens, result.succeeded_without_usage) == (0, 0, 1)


# A count that cannot be right, -1 as some servers send for one they do not know or a JSON true, makes the whole usage
# unknown, even when the other count is a good 5: the line adds no tokens and counts as one without usage.
@pytest.mark.parametrize("good, bad", [("prompt_tokens", "completion_tokens"), ("completion_tokens", "prompt_tokens")])
@pytest.mark.parametrize("count", [-1, True])
async def test_a_token_count_that_cannot_be_right_is_left_out(good: str, bad: str, count: int) -> None:
    result = await _completed_job(_answer("s0-b0-0", {"status_code": 200, "body": {"usage": {good: 5, bad: count}}}))

    assert (result.input_tokens, result.output_tokens, result.succeeded_without_usage) == (0, 0, 1)


# Two lines fail with a 400 whose bodies differ only in a request id, one with the error code batch_expired, and one
# with an error that says nothing. They failed for three reasons, kept in the input's order with their lines counted.
async def test_failed_lines_are_counted_by_reason() -> None:
    result = await _completed_job(
        _answer("s0-b0-0", {"status_code": 400, "body": {"id": "r1", "error": {"message": "prompt too long"}}})
        + _answer("s0-b0-1", None, {"code": "batch_expired", "message": "window passed"})
        + _answer("s0-b0-2", {"status_code": 400, "body": {"id": "r2", "error": {"message": "prompt too long"}}})
        + _answer("s0-b0-3", None, {})
    )

    assert result.failed == 4
    assert result.failures == [
        BatchLineFailure(error_type="HTTP Error 400", error_msg="prompt too long", count=2),
        BatchLineFailure(error_type="batch_expired", error_msg="window passed", count=1),
        BatchLineFailure(error_type="unknown", error_msg="", count=1),
    ]


# Three lines fail with a 503 "busy", a 503 "draining" and a 429 "busy". No two share both status and message, so
# each is a reason of its own.
async def test_failures_that_differ_in_status_or_message_are_apart() -> None:
    result = await _completed_job(
        _answer("s0-b0-0", {"status_code": 503, "body": {"error": {"message": "busy"}}})
        + _answer("s0-b0-1", {"status_code": 503, "body": {"error": {"message": "draining"}}})
        + _answer("s0-b0-2", {"status_code": 429, "body": {"error": {"message": "busy"}}})
    )

    assert [(failure.error_type, failure.error_msg, failure.count) for failure in result.failures] == [
        ("HTTP Error 503", "busy", 1),
        ("HTTP Error 503", "draining", 1),
        ("HTTP Error 429", "busy", 1),
    ]


# The message of a line that failed with a status is the one in its body; without one, the body as JSON, and without a
# body, nothing.
@pytest.mark.parametrize(
    "body, message",
    [
        ({"error": {"message": "prompt too long"}}, "prompt too long"),
        ({"detail": "no such route"}, '{"detail": "no such route"}'),
        (None, ""),
    ],
)
async def test_the_message_of_a_failed_line(body: Optional[dict[str, object]], message: str) -> None:
    result = await _completed_job(_answer("s0-b0-0", {"status_code": 400, "body": body}))

    assert result.failures == [BatchLineFailure(error_type="HTTP Error 400", error_msg=message, count=1)]


# A line that comes back with neither a response nor an error failed for a reason that is not known.
async def test_a_line_with_no_response_and_no_error_failed() -> None:
    result = await _completed_job(_answer("s0-b0-0", None))

    assert result.failures == [BatchLineFailure(error_type="unknown", error_msg="", count=1)]


# The result of a job of one line whose batch was last seen in `status`, or that created no batch when it is None.
def _result(status: Optional[str]) -> BatchJobResult:
    batch = None
    if status is not None:
        batch = Batch(
            id="batch-0", status=status, endpoint="/v1/completions", input_file_id="f", completion_window="24h", created_at=0
        )
    return BatchJobResult(
        batch=batch, status_first_seen={}, submitted_at=0, finished_at=1, lines=1, succeeded=0, failed=0, unanswered=1
    )


# A job's status is its batch's, as last seen: expired here. A job that created no batch is "not_created", and one
# that raised is "error".
@pytest.mark.parametrize(
    "record, status",
    [
        (BatchJobRecord(completion_window="24h", lines=1, result=_result("expired")), "expired"),
        (BatchJobRecord(completion_window="24h", lines=1, result=_result(None)), "not_created"),
        (
            BatchJobRecord(completion_window="24h", lines=1, error=ErrorResponseInfo(error_type="TimeoutError", error_msg="")),
            "error",
        ),
    ],
)
def test_the_status_of_a_job(record: BatchJobRecord, status: str) -> None:
    assert batch_job_status(record) == status
