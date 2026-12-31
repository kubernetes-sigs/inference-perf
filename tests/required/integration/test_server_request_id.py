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
"""Integration tests for ``request_id`` and ``server_request_id`` (#685): the real client
and response parsers against fakes that send complete bodies."""

import json
import re

import pytest

from fake_sglang_server import FakeSGLangServer
from fake_truncating_server import TruncatingSSEServer
from openai_client_harness import run_request_against

from inference_perf.apis.chat import ChatMessage
from inference_perf.apis.responses import ResponsesAPIData
from inference_perf.apis.sglang_generate import SGLangGenerateAPIData
from inference_perf.config import APIConfig, APIType
from inference_perf.datagen.replay.replay_graph_session_datagen import (
    EventOutputRegistry,
    SessionAnthropicMessagesAPIData,
    SessionChatCompletionAPIData,
    WorkerSessionTracker,
)

COMPLETION_CHUNK = json.dumps({"id": "cmpl-1", "choices": [{"index": 0, "text": "hello"}]})
USAGE_CHUNK = json.dumps({"id": "cmpl-1", "choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 1}})
# The usage event, without an id.
USAGE_CHUNK_WITHOUT_ID = json.dumps({"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 1}})


# A one-turn replay event of the given class, with its own registry and tracker.
def make_replay_data(cls: type[SessionChatCompletionAPIData]) -> SessionChatCompletionAPIData:
    return cls(
        messages=[ChatMessage(role="user", content="hi")],
        max_tokens=16,
        event_id="session_1:event_0",
        registry=EventOutputRegistry(),
        worker_tracker=WorkerSessionTracker(),
        completion_queue=None,
        total_events_in_session=1,
        predecessor_event_ids=[],
    )


# Streaming bodies whose first event carries id "cmpl-1": LF, CRLF and lone-CR endings, no space
# after "data:", and that event's JSON split over data lines (alone, or around a comment or field)
# with no id in later events. Each must record server_request_id "cmpl-1" and a 32-hex request_id.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        pytest.param(f"data: {COMPLETION_CHUNK}\n\ndata: {USAGE_CHUNK}\n\ndata: [DONE]\n\n", id="lf"),
        pytest.param(f"data: {COMPLETION_CHUNK}\r\n\r\ndata: {USAGE_CHUNK}\r\n\r\ndata: [DONE]\r\n\r\n", id="crlf"),
        pytest.param(f"data: {COMPLETION_CHUNK}\r\rdata: {USAGE_CHUNK}\r\rdata: [DONE]\r\r", id="cr"),
        pytest.param(f"data:{COMPLETION_CHUNK}\n\ndata:{USAGE_CHUNK}\n\ndata:[DONE]\n\n", id="no-space"),
        pytest.param(
            'data: {"id": "cmpl-1",\ndata: "choices": [{"index": 0, "text": "hello"}]}\n\n'
            f"data: {USAGE_CHUNK_WITHOUT_ID}\n\ndata: [DONE]\n\n",
            id="multi-line-data",
        ),
        pytest.param(
            'data: {"id": "cmpl-1",\n: keepalive\ndata: "choices": [{"index": 0, "text": "hello"}]}\n\n'
            f"data: {USAGE_CHUNK_WITHOUT_ID}\n\ndata: [DONE]\n\n",
            id="comment-between-data",
        ),
        pytest.param(
            'data: {"id": "cmpl-1",\nevent: completion\ndata: "choices": [{"index": 0, "text": "hello"}]}\n\n'
            f"data: {USAGE_CHUNK_WITHOUT_ID}\n\ndata: [DONE]\n\n",
            id="field-between-data",
        ),
    ],
)
async def test_server_request_id_read_from_each_sse_framing(body: str) -> None:
    async with TruncatingSSEServer([], missing_bytes=0, body=body) as server:
        metric = await run_request_against(server.base_url)

    assert metric.error is None
    assert metric.server_request_id == "cmpl-1"
    assert metric.request_id is not None
    assert re.fullmatch(r"[0-9a-f]{32}", metric.request_id)


# A streaming completion body whose first event is a ping with no id, followed by
# events with id "cmpl-1". Must record server_request_id "cmpl-1".
@pytest.mark.asyncio
async def test_server_request_id_read_past_an_event_without_one() -> None:
    ping = json.dumps({"type": "ping"})
    async with TruncatingSSEServer([ping, COMPLETION_CHUNK, USAGE_CHUNK, "[DONE]"], missing_bytes=0) as server:
        metric = await run_request_against(server.base_url)

    assert metric.error is None
    assert metric.server_request_id == "cmpl-1"


# A complete streaming 200 whose first event carries id "cmpl-1" and whose second is
# an OpenAI error object. Must record an InBandError failure with server_request_id
# "cmpl-1".
@pytest.mark.asyncio
async def test_server_request_id_kept_on_an_in_band_error() -> None:
    error_frame = json.dumps({"error": {"message": "The model is overloaded", "type": "server_error", "code": 503}})
    async with TruncatingSSEServer([COMPLETION_CHUNK, error_frame, "[DONE]"], missing_bytes=0) as server:
        metric = await run_request_against(server.base_url)

    assert metric.error is not None
    assert metric.error.error_type == "InBandError"
    assert metric.server_request_id == "cmpl-1"


# Replayed chat turns against a body with id "chatcmpl-r1", and replayed Anthropic turns
# against a body whose message id is "msg_r1", each streamed and unary. Each must
# record that ID as server_request_id.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data_cls", "api_type", "streaming", "body", "expected"),
    [
        pytest.param(
            SessionChatCompletionAPIData,
            APIType.Chat,
            True,
            'data: {"id": "chatcmpl-r1", "choices": [{"index": 0, "delta": {"content": "hello"}}]}\n\n'
            'data: {"id": "chatcmpl-r1", "choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 1}}\n\n'
            "data: [DONE]\n\n",
            "chatcmpl-r1",
            id="chat-streaming",
        ),
        pytest.param(
            SessionChatCompletionAPIData,
            APIType.Chat,
            False,
            json.dumps(
                {
                    "id": "chatcmpl-r1",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 1},
                }
            ),
            "chatcmpl-r1",
            id="chat-unary",
        ),
        pytest.param(
            SessionAnthropicMessagesAPIData,
            APIType.AnthropicMessages,
            True,
            "event: message_start\n"
            'data: {"type": "message_start", "message": {"id": "msg_r1", "usage": {"input_tokens": 4}}}\n\n'
            "event: content_block_delta\n"
            'data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello"}}\n\n'
            "event: message_delta\n"
            'data: {"type": "message_delta", "usage": {"output_tokens": 1}}\n\n'
            "event: message_stop\n"
            'data: {"type": "message_stop"}\n\n',
            "msg_r1",
            id="anthropic-streaming",
        ),
        pytest.param(
            SessionAnthropicMessagesAPIData,
            APIType.AnthropicMessages,
            False,
            json.dumps(
                {
                    "id": "msg_r1",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "hello"}],
                    "usage": {"input_tokens": 4, "output_tokens": 1},
                }
            ),
            "msg_r1",
            id="anthropic-unary",
        ),
    ],
)
async def test_server_request_id_read_for_each_replay_api_data(
    data_cls: type[SessionChatCompletionAPIData],
    api_type: APIType,
    streaming: bool,
    body: str,
    expected: str,
) -> None:
    content_type = "text/event-stream" if streaming else "application/json"
    data = make_replay_data(data_cls)
    async with TruncatingSSEServer([], missing_bytes=0, body=body, content_type=content_type) as server:
        metric = await run_request_against(server.base_url, APIConfig(type=api_type, streaming=streaming), data)

    assert metric.error is None
    assert metric.server_request_id == expected


# SGLang /generate, streamed and unary, against a fake whose meta_info carries id "fake"
# and that sends no x-request-id. Each must record server_request_id "fake".
@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False], ids=["streaming", "unary"])
async def test_server_request_id_read_from_sglang_meta_info(streaming: bool) -> None:
    api_config = APIConfig(type=APIType.SGLangGenerate, streaming=streaming)
    async with FakeSGLangServer(["hello"], incremental=False) as server:
        metric = await run_request_against(server.base_url, api_config, SGLangGenerateAPIData(prompt="hi", max_tokens=1))

    assert metric.error is None
    assert metric.server_request_id == "fake"


# A streamed Responses API body opening with response.created for response "resp_1",
# then a text delta and response.completed. Must record server_request_id "resp_1".
@pytest.mark.asyncio
async def test_server_request_id_read_from_responses_api() -> None:
    events = [
        json.dumps({"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}}),
        json.dumps({"type": "response.output_text.delta", "item_id": "msg_1", "delta": "hello"}),
        json.dumps(
            {
                "type": "response.completed",
                "response": {"id": "resp_1", "status": "completed", "usage": {"input_tokens": 4, "output_tokens": 1}},
            }
        ),
    ]
    data = ResponsesAPIData(messages=[ChatMessage(role="user", content="hi")], max_tokens=1)
    async with TruncatingSSEServer(events, missing_bytes=0) as server:
        metric = await run_request_against(server.base_url, APIConfig(type=APIType.Responses, streaming=True), data)

    assert metric.error is None
    assert metric.server_request_id == "resp_1"
