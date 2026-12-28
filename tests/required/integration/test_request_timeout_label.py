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
"""Integration tests for #1341: a request timeout is labelled ``Timeout`` once the response has started.

A server sends the start of a 200 and then goes silent, so the client's own
timeout ends the request while the body is being read.
"""

import asyncio
from functools import partial
from unittest.mock import patch

import openai_client_harness
from openai_client_harness import ConcreteOpenAIClient, run_request_against

from inference_perf.reportgen.base import summarize_requests

HEADERS = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 1000\r\n\r\n"
CHUNK = b'data: {"choices":[{"text":"Hello "}]}\n\n'
ONE_TIMEOUT = {"Timeout": {"count": 1, "messages": [{"message": "Request timed out"}]}}


# Sends one streaming request with a 0.3 s timeout to a server that answers with `sent` and then nothing.
# Returns the report's failures.by_label for it, e.g. {"Timeout": {"count": 1, "messages": [...]}}.
async def _failures_when_server_stalls_after(sent: bytes) -> object:
    # Reads the request headers, writes `sent`, then waits for the client to hang up.
    async def stall(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(sent)
        await reader.read()
        writer.close()

    # The harness builds its client without a request timeout, so this adds one.
    client_with_timeout = partial(ConcreteOpenAIClient, timeout=0.3)
    async with await asyncio.start_server(stall, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        with patch.object(openai_client_harness, "ConcreteOpenAIClient", client_with_timeout):
            metric = await run_request_against(f"http://127.0.0.1:{port}")
    return summarize_requests([metric], [50.0]).failures["by_label"]


# The server stalls after the response headers -> one "Timeout" failure with the message "Request timed out".
async def test_timeout_after_the_headers_is_labelled_timeout() -> None:
    assert await _failures_when_server_stalls_after(HEADERS) == ONE_TIMEOUT


# The server stalls after one "Hello " chunk -> one "Timeout" failure with the message "Request timed out".
async def test_timeout_mid_stream_is_labelled_timeout() -> None:
    assert await _failures_when_server_stalls_after(HEADERS + CHUNK) == ONE_TIMEOUT
