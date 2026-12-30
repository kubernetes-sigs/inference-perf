# Copyright 2025 The Kubernetes Authors.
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
"""Lets whoever sends a request learn what the response parsers read of its response:
when its first token arrives, and the ID the server gave it.

The parsers sit several calls below the load generator and the client, inside
the API data classes and the stream parser. A context variable carries the
callback down without each of them passing it on: an asyncio task has its own
context, so a callback set in the task that sends a request is seen only by that
request.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator, Optional

_ON_FIRST_TOKEN: ContextVar[Optional[Callable[[], None]]] = ContextVar("inference_perf_on_first_token", default=None)
_ON_SERVER_REQUEST_ID: ContextVar[Optional[Callable[[str], None]]] = ContextVar(
    "inference_perf_on_server_request_id", default=None
)


def watch_first_token(callback: Callable[[], None]) -> None:
    """Have ``callback`` called when the request sent from the current task receives its first token."""
    _ON_FIRST_TOKEN.set(callback)


def notify_first_token() -> None:
    """Report the first token of the response being read in the current task."""
    callback = _ON_FIRST_TOKEN.get()
    if callback is not None:
        callback()


@contextmanager
def watch_server_request_id(callback: Callable[[str], None]) -> Iterator[None]:
    """Have ``callback`` called with the server's ID of each response this task parses in the block."""
    token = _ON_SERVER_REQUEST_ID.set(callback)
    try:
        yield
    finally:
        _ON_SERVER_REQUEST_ID.reset(token)


def notify_server_request_id(request_id: str) -> None:
    """Report the server's ID for the response being parsed in the current task."""
    callback = _ON_SERVER_REQUEST_ID.get()
    if callback is not None:
        callback(request_id)


def server_request_id_of(data: object) -> Optional[str]:
    """The ID the server gave a request, carried by one parsed body or stream
    frame, or None if this one carries none.

    It is read from the top level, else from ``message``, ``meta_info`` or
    ``response``, where Anthropic's ``message_start`` event, SGLang's /generate and
    the Responses API's ``response.created`` event carry it. A string or an integer
    counts; a bool or a blank string does not.
    """
    if not isinstance(data, dict):
        return None
    for holder in (data, data.get("message"), data.get("meta_info"), data.get("response")):
        if isinstance(holder, dict):
            candidate = holder.get("id")
            # bool is a subclass of int, so True would otherwise read as "True".
            if isinstance(candidate, (str, int)) and not isinstance(candidate, bool) and str(candidate).strip():
                return str(candidate)
    return None


def report_server_request_id(body: object) -> None:
    """Report the server's ID carried by a parsed unary body, if it carries one."""
    if (request_id := server_request_id_of(body)) is not None:
        notify_server_request_id(request_id)
