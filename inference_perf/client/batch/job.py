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
from collections import Counter
from typing import Callable, Mapping, Optional

from pydantic import ValidationError

from inference_perf.apis.base import parse_error_message
from inference_perf.client.batch.client import BatchClient, parse_batch_output
from inference_perf.client.batch.jsonl import BatchInput
from inference_perf.client.batch.models import (
    BatchJobResult,
    BatchLineError,
    BatchLineFailure,
    BatchLineResponse,
    BatchLineUsage,
    BatchOutputLine,
)

logger = logging.getLogger(__name__)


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


def _line_failure(answer: BatchOutputLine) -> tuple[str, str]:
    """Why a line whose answer is not a 200 failed, as an error type and a message: its HTTP status and the message
    in its body, or the code and message of its error."""
    if answer.response is not None:
        body = answer.response.body
        message = parse_error_message(json.dumps(body)) if body is not None else ""
        return f"HTTP Error {answer.response.status_code}", message
    error = answer.error if answer.error is not None else BatchLineError()
    return error.code or "unknown", error.message or ""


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
    # Counted by reason, so a batch that fails on every line does not keep every line's error.
    failures: Counter[tuple[str, str]] = Counter()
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
            failures[_line_failure(answer)] += 1

    return BatchJobResult(
        batch=poll.batch,
        status_first_seen=poll.status_first_seen,
        submitted_at=submitted_at,
        finished_at=client.clock(),
        lines=lines,
        succeeded=succeeded,
        failed=failures.total(),
        unanswered=unanswered,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        succeeded_without_usage=succeeded_without_usage,
        failures=[
            BatchLineFailure(error_type=error_type, error_msg=error_msg, count=count)
            for (error_type, error_msg), count in failures.items()
        ],
    )
