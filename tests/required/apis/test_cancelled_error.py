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
"""Which error a request cancelled in flight records: ClientCancelled or StageTeardownCancelled."""

import asyncio

from inference_perf.apis.base import (
    CLIENT_CANCEL_MESSAGE,
    CLIENT_CANCELLED_ERROR_TYPE,
    STAGE_TEARDOWN_CANCELLED_ERROR_TYPE,
    ErrorResponseInfo,
    cancelled_error,
    is_cancelled,
)


# A CancelledError carrying the client-cancel message records ClientCancelled; one with no
# message (stage teardown) or another message records StageTeardownCancelled.
def test_cancelled_error_reads_the_cancel_message() -> None:
    assert cancelled_error(asyncio.CancelledError(CLIENT_CANCEL_MESSAGE)).error_type == CLIENT_CANCELLED_ERROR_TYPE
    assert cancelled_error(asyncio.CancelledError()).error_type == STAGE_TEARDOWN_CANCELLED_ERROR_TYPE
    assert cancelled_error(asyncio.CancelledError("other")).error_type == STAGE_TEARDOWN_CANCELLED_ERROR_TYPE


# Both cancellation types count as cancelled; a TimeoutError failure and a success (None) do not.
def test_is_cancelled_covers_both_types_only() -> None:
    assert is_cancelled(ErrorResponseInfo(error_type=CLIENT_CANCELLED_ERROR_TYPE, error_msg="x"))
    assert is_cancelled(ErrorResponseInfo(error_type=STAGE_TEARDOWN_CANCELLED_ERROR_TYPE, error_msg="x"))
    assert not is_cancelled(ErrorResponseInfo(error_type="TimeoutError", error_msg="x"))
    assert not is_cancelled(None)
