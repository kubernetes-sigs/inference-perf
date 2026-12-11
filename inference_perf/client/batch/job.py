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
"""Runs one batch job: upload its input file, create the batch, wait for it to end, then download its output
and error files and count how each input line was answered."""

import json
import logging
from typing import Callable, Mapping, Optional

from pydantic import BaseModel, ValidationError

from inference_perf.apis import ErrorResponseInfo
from inference_perf.client.batch.client import BatchClient, parse_batch_output
from inference_perf.client.batch.jsonl import BatchInput
from inference_perf.client.batch.models import Batch, BatchLineError, BatchLineResponse, BatchLineUsage, BatchOutputLine

logger = logging.getLogger(__name__)


class BatchJobResult(BaseModel):
    """How one batch job went. Times are on the batch client's clock."""

    # The batch as the last poll returned it. Its status is an end state unless the wait was stopped first. None
    # when the job was stopped before it created its batch.
    batch: Optional[Batch]
    # For each status the polls returned, the time of the first poll that returned it.
    status_first_seen: dict[str, float]
    # Before the upload began, and after the last download, or after the last poll when nothing was downloaded.
    submitted_at: float
    finished_at: float
    # Input lines, and how many were answered with status 200, with a failure (another status or an error
    # line), or not at all.
    lines: int
    succeeded: int
    failed: int
    unanswered: int
    # The tokens the lines that succeeded used, as the `usage` of their answers reports them, and how many of those
    # answers reported none.
    input_tokens: int = 0
    output_tokens: int = 0
    succeeded_without_usage: int = 0
    # Why each failed line failed, in the input's order.
    failures: list[ErrorResponseInfo] = []


class BatchJobRecord(BaseModel):
    """One batch job of a stage, as the batch reports read it."""

    # The completion window the batch was asked to meet, such as "24h".
    completion_window: str
    lines: int
    # How the job went, or None when it raised, and then what it raised.
    result: Optional[BatchJobResult] = None
    error: Optional[ErrorResponseInfo] = None


def batch_job_status(record: BatchJobRecord) -> str:
    """The status the job's batch was last seen in, "not_created" if the job created none, or "error" if it raised."""
    if record.result is None:
        return "error"
    if record.result.batch is None:
        return "not_created"
    return record.result.batch.status


def _line_usage(response: BatchLineResponse) -> Optional[BatchLineUsage]:
    """The token counts the response's body reports, or None when it reports none."""
    reported = response.body.get("usage") if response.body is not None else None
    try:
        usage = BatchLineUsage.model_validate(reported)
    except ValidationError:
        return None
    if usage.prompt_tokens is None and usage.completion_tokens is None:
        return None
    return usage


def _line_failure(answer: BatchOutputLine) -> ErrorResponseInfo:
    """Why a line whose answer is not a 200 failed: its HTTP status and body, or the code and message of its error."""
    if answer.response is not None:
        body = answer.response.body
        return ErrorResponseInfo(
            error_type=f"HTTP Error {answer.response.status_code}", error_msg=json.dumps(body) if body is not None else ""
        )
    error = answer.error if answer.error is not None else BatchLineError()
    return ErrorResponseInfo(error_type=error.code or "unknown", error_msg=error.message or "")


async def run_batch_job(
    client: BatchClient,
    batch_input: BatchInput,
    *,
    filename: str,
    completion_window: str,
    metadata: Mapping[str, str],
    poll_interval_sec: float,
    should_stop: Callable[[], bool],
) -> BatchJobResult:
    """Submit `batch_input` as one batch and wait for it to end, or until `should_stop` answers true.

    `should_stop` is asked once the file has uploaded, before the batch is created, and after each poll.
    """
    submitted_at = client.clock()
    lines = len(batch_input.custom_ids)
    uploaded = await client.upload_file(batch_input.content, filename)
    # A stop that came while the file uploaded ends the job here, so no batch is created after it.
    if should_stop():
        return BatchJobResult(
            batch=None,
            status_first_seen={},
            submitted_at=submitted_at,
            finished_at=client.clock(),
            lines=lines,
            succeeded=0,
            failed=0,
            unanswered=lines,
        )
    created = await client.create_batch(uploaded.id, batch_input.endpoint, completion_window, metadata)
    # Logged before the wait, so a batch whose job fails later can still be found on the server.
    logger.info("Created batch %s from %s", created.id, filename)
    poll = await client.wait_for_batch(created.id, poll_interval_sec, should_stop)

    # A batch that has not ended has neither file yet.
    answers: dict[str, BatchOutputLine] = {}
    for file_id in (poll.batch.output_file_id, poll.batch.error_file_id):
        if file_id is not None:
            answers.update((line.custom_id, line) for line in parse_batch_output(await client.download_file(file_id)))

    # Counted by the input's custom_ids, so a line the input does not hold counts for nothing.
    succeeded = unanswered = 0
    input_tokens = output_tokens = succeeded_without_usage = 0
    failures: list[ErrorResponseInfo] = []
    for custom_id in batch_input.custom_ids:
        answer = answers.get(custom_id)
        if answer is None:
            unanswered += 1
        elif answer.response is not None and answer.response.status_code == 200:
            succeeded += 1
            usage = _line_usage(answer.response)
            if usage is None:
                succeeded_without_usage += 1
            else:
                input_tokens += usage.prompt_tokens or 0
                output_tokens += usage.completion_tokens or 0
        else:
            failures.append(_line_failure(answer))

    return BatchJobResult(
        batch=poll.batch,
        status_first_seen=poll.status_first_seen,
        submitted_at=submitted_at,
        finished_at=client.clock(),
        lines=lines,
        succeeded=succeeded,
        failed=len(failures),
        unanswered=unanswered,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        succeeded_without_usage=succeeded_without_usage,
        failures=failures,
    )
