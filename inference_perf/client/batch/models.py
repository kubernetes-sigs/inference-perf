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
"""The OpenAI Batch API objects the batch client reads, and what it keeps of each batch job.

The objects' field names follow the OpenAI API reference, which llm-d-batch-gateway serves too. Fields not
declared here are ignored.
"""

from typing import Optional

from pydantic import BaseModel, Field, StrictInt

from inference_perf.apis import ErrorResponseInfo


class BatchFile(BaseModel):
    """The file object POST /v1/files returns."""

    id: str


class BatchRequestCounts(BaseModel):
    total: int = 0
    completed: int = 0
    failed: int = 0


class BatchError(BaseModel):
    """One reason a batch failed validation, such as a malformed input line."""

    code: Optional[str] = None
    message: Optional[str] = None
    param: Optional[str] = None
    line: Optional[int] = None


class BatchErrors(BaseModel):
    data: list[BatchError] = []


class Batch(BaseModel):
    """The batch object /v1/batches returns. Timestamps are Unix seconds on the server's clock."""

    id: str
    status: str
    endpoint: str
    input_file_id: str
    completion_window: str
    created_at: int
    in_progress_at: Optional[int] = None
    finalizing_at: Optional[int] = None
    completed_at: Optional[int] = None
    failed_at: Optional[int] = None
    expired_at: Optional[int] = None
    expires_at: Optional[int] = None
    cancelling_at: Optional[int] = None
    cancelled_at: Optional[int] = None
    output_file_id: Optional[str] = None
    error_file_id: Optional[str] = None
    request_counts: BatchRequestCounts = Field(default_factory=BatchRequestCounts)
    errors: Optional[BatchErrors] = None


class BatchLineResponse(BaseModel):
    """The HTTP response the server got for one input line."""

    status_code: int
    request_id: Optional[str] = None
    body: Optional[dict[str, object]] = None


class BatchLineUsage(BaseModel):
    """The token counts of the `usage` in a line's response body. Anything but a whole number from 0 up, such as
    the -1 a server may send for a count it does not know, makes the usage invalid."""

    prompt_tokens: Optional[StrictInt] = Field(default=None, ge=0)
    completion_tokens: Optional[StrictInt] = Field(default=None, ge=0)


class BatchLineError(BaseModel):
    """Why one input line got no response, such as batch_expired."""

    code: Optional[str] = None
    message: Optional[str] = None


class BatchOutputLine(BaseModel):
    """One line of an output or error file: the answer to the input line with the same custom_id."""

    custom_id: str
    response: Optional[BatchLineResponse] = None
    error: Optional[BatchLineError] = None


class BatchLineFailure(BaseModel):
    """One reason lines of a batch failed, and how many failed for it."""

    error_type: str
    error_msg: str
    count: int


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
    # Why the lines that failed did, in the input's order.
    failures: list[BatchLineFailure] = []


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
