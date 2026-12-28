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

from inference_perf.apis import RequestLifecycleMetric
from inference_perf.config import APIConfig, APIType
from inference_perf.reportgen.base import summarize_requests

HEADERS = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 1000\r\n\r\n"
CHUNK = b'data: {"choices":[{"text":"Hello "}]}\n\n'
ONE_TIMEOUT = {"Timeout": {"count": 1, "messages": [{"message": "Request timed out"}]}}


# Sends one completion request, streaming or not, with a 1 s timeout to a server that answers with `sent` and then nothing.
# Returns the metric recorded for it. 1 s leaves a slow machine time to deliver `sent` before the timeout.
async def _metric_when_server_stalls_after(sent: bytes, streaming: bool = True) -> RequestLifecycleMetric:
    # Reads the request headers, writes `sent`, then waits for the client to hang up.
    async def stall(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(sent)
        await reader.read()
        writer.close()

    # The harness builds its client without a request timeout, so this adds one.
    client_with_timeout = partial(ConcreteOpenAIClient, timeout=1.0)
    async with await asyncio.start_server(stall, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        with patch.object(openai_client_harness, "ConcreteOpenAIClient", client_with_timeout):
            api_config = APIConfig(type=APIType.Completion, streaming=streaming)
            return await run_request_against(f"http://127.0.0.1:{port}", api_config)


# The server stalls after the response headers -> one "Timeout" failure with the message "Request timed out".
async def test_timeout_after_the_headers_is_labelled_timeout() -> None:
    metric = await _metric_when_server_stalls_after(HEADERS)
    assert summarize_requests([metric], [50.0]).failures["by_label"] == ONE_TIMEOUT


# The server stalls after one "Hello " chunk -> one "Timeout" failure with the message "Request timed out".
# The recorded response holds "Hello", so the timeout did fire mid-stream.
async def test_timeout_mid_stream_is_labelled_timeout() -> None:
    metric = await _metric_when_server_stalls_after(HEADERS + CHUNK)
    assert "Hello" in (metric.response_data or "")
    assert summarize_requests([metric], [50.0]).failures["by_label"] == ONE_TIMEOUT


# The same stall after the headers with streaming off, the default -> the same single "Timeout" failure.
async def test_non_streaming_timeout_after_the_headers_is_labelled_timeout() -> None:
    metric = await _metric_when_server_stalls_after(HEADERS, streaming=False)
    assert summarize_requests([metric], [50.0]).failures["by_label"] == ONE_TIMEOUT
