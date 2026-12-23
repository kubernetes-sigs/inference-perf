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

import json
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from inference_perf.apis import AnthropicMessagesAPIData, ChatMessage, InferenceInfo
from inference_perf.apis.response_errors import EmptyResponseError, InBandError
from inference_perf.config import APIConfig, APIType
from inference_perf.datagen.replay.replay_graph_session_datagen import (
    EventOutputRegistry,
    SessionAnthropicMessagesAPIData,
    WorkerSessionTracker,
)


def _mock_tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.count_tokens.side_effect = lambda text, *args, **kwargs: len((text or "").split())
    return tokenizer


def _mock_response(payload: dict[str, Any]) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=payload)
    return response


def _mock_stream_response(chunks: list[bytes]) -> MagicMock:
    response = MagicMock()
    content = MagicMock()
    response.content = content

    async def mock_iter_any() -> AsyncGenerator[bytes, None]:
        for chunk in chunks:
            yield chunk

    content.iter_any = mock_iter_any
    return response


@pytest.mark.asyncio
async def test_anthropic_messages_request_body_with_tools() -> None:
    data = AnthropicMessagesAPIData(
        messages=[
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="What is the weather in Paris?"),
            ChatMessage(
                role="assistant",
                tool_calls=[
                    {
                        "id": "toolu_01",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                    }
                ],
            ),
            ChatMessage(role="tool", content="Sunny", tool_call_id="toolu_01"),
        ],
        tool_definitions=[
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get current weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ],
    )

    assert data.get_api_type() == APIType.AnthropicMessages
    assert data.get_route() == "/v1/messages"
    assert await data.to_request_body("claude-sonnet", 128, False, False) == {
        "model": "claude-sonnet",
        "system": "Be concise.",
        "messages": [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_01",
                        "name": "get_weather",
                        "input": {"city": "Paris"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "Sunny"}],
            },
        ],
        "max_tokens": 128,
        "stream": False,
        "tools": [
            {
                "name": "get_weather",
                "description": "Get current weather",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ],
    }


@pytest.mark.asyncio
async def test_anthropic_messages_process_response_reports_client_count_with_server_provenance() -> None:
    data = AnthropicMessagesAPIData(messages=[ChatMessage(role="user", content="hello there")])
    response = _mock_response(
        {
            "content": [{"type": "text", "text": "hello back"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 5},
        }
    )

    info = await data.process_response(
        response=response,
        config=APIConfig(type=APIType.AnthropicMessages),
        tokenizer=_mock_tokenizer(),
    )

    assert info.request_metrics.text.input_tokens == 3
    assert info.response_metrics is not None
    # output_tokens is the client re-tokenized count ("hello back" -> 2),
    # the server's output_tokens stays in server_usage for provenance (#885).
    assert info.response_metrics.output_tokens == 2
    assert info.response_metrics.server_usage == {"input_tokens": 3, "output_tokens": 5}
    assert info.response_metrics.finish_reason == "end_turn"
    assert info.extra_info["stop_reason"] == "end_turn"


# Unary 200 whose body is Anthropic's `{"type": "error", "error": {...}}`. Must raise
# InBandError carrying that body as its message rather than return a zero-token success.
@pytest.mark.asyncio
async def test_anthropic_messages_process_response_in_band_error_body_raises() -> None:
    data = AnthropicMessagesAPIData(messages=[ChatMessage(role="user", content="hello there")])
    body = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}

    with pytest.raises(InBandError) as exc_info:
        await data.process_response(
            response=_mock_response(body),
            config=APIConfig(type=APIType.AnthropicMessages),
            tokenizer=_mock_tokenizer(),
        )

    assert json.loads(str(exc_info.value)) == body


@pytest.mark.asyncio
async def test_anthropic_messages_streaming_preserves_usage_across_events() -> None:
    data = AnthropicMessagesAPIData(messages=[ChatMessage(role="user", content="hello there")])
    response = _mock_stream_response(
        [
            b'data: {"type": "message_start", "message": {"usage": {"input_tokens": 3}}}\n\n',
            b'data: {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}\n\n',
            b'data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello"}}\n\n',
            b'data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " back"}}\n\n',
            b'data: {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}}\n\n',
            b'data: {"type": "message_stop"}\n\n',
        ]
    )

    info = await data.process_response(
        response=response,
        config=APIConfig(type=APIType.AnthropicMessages, streaming=True),
        tokenizer=_mock_tokenizer(),
    )

    assert info.request_metrics.text.input_tokens == 3
    assert info.response_metrics is not None
    # Client count ("hello back" -> 2), not the server's output_tokens=5 (#885).
    assert info.response_metrics.output_tokens == 2
    assert info.response_metrics.server_usage == {"input_tokens": 3, "output_tokens": 5}
    # The message_delta event's stop_reason is the Anthropic spelling of finish_reason.
    assert info.response_metrics.finish_reason == "end_turn"
    assert info.extra_info["output_text"] == "hello back"
    assert info.extra_info["output_message"] == {"role": "assistant", "content": "hello back"}


@pytest.mark.asyncio
async def test_session_anthropic_messages_records_tool_use_for_replay() -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    data = SessionAnthropicMessagesAPIData(
        messages=[ChatMessage(role="user", content="Use the weather tool")],
        event_id="session_1:event_1",
        registry=registry,
        worker_tracker=tracker,
        completion_queue=None,
        total_events_in_session=1,
    )
    response = _mock_response(
        {
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_01",
                    "name": "get_weather",
                    "input": {"city": "Paris"},
                }
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 4, "output_tokens": 6},
        }
    )

    info = await data.process_response(
        response=response,
        config=APIConfig(type=APIType.AnthropicMessages),
        tokenizer=_mock_tokenizer(),
    )

    assert info.output_text is None
    assert info.response_metrics is not None
    # Count the tool name and arguments; keep the server count separately.
    assert info.response_metrics.output_tokens == 3
    assert info.response_metrics.server_usage == {"input_tokens": 4, "output_tokens": 6}
    assert info.response_metrics.finish_reason == "tool_use"
    assert registry.get_output_by_event_id("session_1:event_1") == ""
    assert registry.get_message_by_event_id("session_1:event_1") == {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "toolu_01",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
            }
        ],
    }
    assert tracker.is_event_completed("session_1", "event_1")


@pytest.mark.asyncio
async def test_session_anthropic_messages_streaming_records_tool_use_for_replay() -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    data = SessionAnthropicMessagesAPIData(
        messages=[ChatMessage(role="user", content="Use the weather tool")],
        event_id="session_1:event_1",
        registry=registry,
        worker_tracker=tracker,
        completion_queue=None,
        total_events_in_session=1,
    )
    response = _mock_stream_response(
        [
            b'data: {"type": "message_start", "message": {"usage": {"input_tokens": 4}}}\n\n',
            (
                b'data: {"type": "content_block_start", "index": 0, '
                b'"content_block": {"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {}}}\n\n'
            ),
            (
                b'data: {"type": "content_block_delta", "index": 0, '
                b'"delta": {"type": "input_json_delta", "partial_json": "{\\"city\\":"}}\n\n'
            ),
            (
                b'data: {"type": "content_block_delta", "index": 0, '
                b'"delta": {"type": "input_json_delta", "partial_json": "\\"Paris\\"}"}}\n\n'
            ),
            b'data: {"type": "content_block_stop", "index": 0}\n\n',
            b'data: {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 6}}\n\n',
            b'data: {"type": "message_stop"}\n\n',
        ]
    )

    info = await data.process_response(
        response=response,
        config=APIConfig(type=APIType.AnthropicMessages, streaming=True),
        tokenizer=_mock_tokenizer(),
    )

    assert info.output_text is None
    assert info.request_metrics.text.input_tokens == 4
    assert info.response_metrics is not None
    assert info.response_metrics.output_tokens == 2
    assert info.response_metrics.server_usage == {"input_tokens": 4, "output_tokens": 6}
    assert info.response_metrics.finish_reason == "tool_use"
    assert registry.get_output_by_event_id("session_1:event_1") == ""
    assert registry.get_message_by_event_id("session_1:event_1") == {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "toolu_01",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
            }
        ],
    }
    assert tracker.is_event_completed("session_1", "event_1")


@pytest.mark.asyncio
async def test_anthropic_unary_without_usage_falls_back_to_client_count() -> None:
    """No usage reported: output is the client count and server_usage is None (#885)."""
    data = AnthropicMessagesAPIData(messages=[ChatMessage(role="user", content="hello there")])
    response = _mock_response(
        {
            "content": [{"type": "text", "text": "hello back"}],
            "stop_reason": "end_turn",
        }
    )

    info = await data.process_response(
        response=response,
        config=APIConfig(type=APIType.AnthropicMessages),
        tokenizer=_mock_tokenizer(),
    )

    assert info.response_metrics is not None
    assert info.response_metrics.output_tokens == 2
    assert info.response_metrics.server_usage is None


@pytest.mark.asyncio
async def test_anthropic_streaming_without_usage_falls_back_to_client_count() -> None:
    """Streaming with no usage chunk: client count, no server provenance (#885)."""
    data = AnthropicMessagesAPIData(messages=[ChatMessage(role="user", content="hello there")])
    response = _mock_stream_response(
        [
            b'data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello back"}}\n\n',
            b'data: {"type": "message_stop"}\n\n',
        ]
    )

    info = await data.process_response(
        response=response,
        config=APIConfig(type=APIType.AnthropicMessages, streaming=True),
        tokenizer=_mock_tokenizer(),
    )

    assert info.response_metrics is not None
    assert info.response_metrics.output_tokens == 2
    assert info.response_metrics.server_usage is None


# Replayed unary Anthropic turn whose 200 body is `{"type": "error", "error": {...}}`.
# Must raise InBandError and register no output for the event, so the client's
# failure path, not the success path, settles the session.
@pytest.mark.asyncio
async def test_session_anthropic_messages_in_band_error_body_raises() -> None:
    registry = EventOutputRegistry()
    data = SessionAnthropicMessagesAPIData(
        messages=[ChatMessage(role="user", content="hello there")],
        event_id="session_1:event_1",
        registry=registry,
        worker_tracker=WorkerSessionTracker(),
        completion_queue=None,
        total_events_in_session=1,
    )
    body = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}

    with pytest.raises(InBandError) as exc_info:
        await data.process_response(
            response=_mock_response(body),
            config=APIConfig(type=APIType.AnthropicMessages),
            tokenizer=_mock_tokenizer(),
        )

    assert json.loads(str(exc_info.value)) == body
    assert registry.get_output_by_event_id("session_1:event_1") is None


def _replayed_request() -> SessionAnthropicMessagesAPIData:
    return SessionAnthropicMessagesAPIData(
        messages=[ChatMessage(role="user", content="hello there")],
        event_id="event_000",
        registry=EventOutputRegistry(),
        worker_tracker=WorkerSessionTracker(),
        completion_queue=None,
        total_events_in_session=1,
    )


# A direct or a replayed request, unary or streamed, whose usage splits a 223-token prompt the way
# the Messages API does: input_tokens holds only the uncached part. Expects the whole prompt as the
# request's input tokens, with the server's usage kept as sent. Null cache fields count as 0.
@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["unary", "streaming"])
@pytest.mark.parametrize("replayed", [False, True], ids=["direct", "replay"])
@pytest.mark.parametrize(
    "usage, expected",
    [
        ({"input_tokens": 31, "cache_read_input_tokens": 192, "cache_creation_input_tokens": 0}, 223),
        ({"input_tokens": 31, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 92}, 223),
        ({"input_tokens": 223, "cache_read_input_tokens": None, "cache_creation_input_tokens": None}, 223),
    ],
    ids=["read", "read and created", "null"],
)
async def test_input_tokens_include_cached_prompt_tokens(
    usage: dict[str, int | None], expected: int, replayed: bool, streaming: bool
) -> None:
    data = _replayed_request() if replayed else AnthropicMessagesAPIData(messages=[ChatMessage(role="user", content="hello")])
    if streaming:
        start = {"type": "message_start", "message": {"usage": usage}}
        delta = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}
        response = _mock_stream_response([f"data: {json.dumps(event)}\n\n".encode() for event in (start, delta)])
    else:
        response = _mock_response({"content": [{"type": "text", "text": "hi"}], "usage": usage})

    info = await data.process_response(
        response=response,
        config=APIConfig(type=APIType.AnthropicMessages, streaming=streaming),
        tokenizer=_mock_tokenizer(),
    )

    assert info.request_metrics.text.input_tokens == expected
    assert info.response_metrics is not None
    assert info.response_metrics.server_usage == usage


# A direct or a replayed request for one unary Messages body, which may be any JSON value.
async def _process_unary(body: object, replayed: bool) -> InferenceInfo:
    data = _replayed_request() if replayed else AnthropicMessagesAPIData(messages=[ChatMessage(role="user", content="hello")])
    response = MagicMock()
    response.json = AsyncMock(return_value=body)
    return await data.process_response(
        response=response, config=APIConfig(type=APIType.AnthropicMessages), tokenizer=_mock_tokenizer()
    )


# A direct or a replayed unary 200 whose body is not a Messages response: no content, usage without content, content
# that is not a list, a block without a type, usage that is not an object, a body that is not an object. Each raises
# ValidationError instead of returning a zero-token success.
@pytest.mark.asyncio
@pytest.mark.parametrize("replayed", [False, True], ids=["direct", "replay"])
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"usage": {"input_tokens": 3, "output_tokens": 2}},
        {"content": "hi"},
        {"content": [{"text": "hi"}]},
        {"content": [], "usage": 3},
        [1, 2],
    ],
    ids=[
        "no content",
        "usage without content",
        "content not a list",
        "block without a type",
        "usage not an object",
        "not an object",
    ],
)
async def test_unary_body_without_the_messages_shape_raises(body: object, replayed: bool) -> None:
    with pytest.raises(ValidationError):
        await _process_unary(body, replayed)


# A direct or a replayed unary body with no text, no thinking, no tool call, no usage and no stop reason ->
# EmptyResponseError, so the request fails and a replayed session does not go on with "" as the reply.
@pytest.mark.asyncio
@pytest.mark.parametrize("replayed", [False, True], ids=["direct", "replay"])
@pytest.mark.parametrize(
    "body",
    [{"content": []}, {"content": [{"type": "text", "text": ""}]}, {"content": [{"type": "text"}]}],
    ids=["no blocks", "empty text", "text block without text"],
)
async def test_unary_body_with_nothing_generated_raises(body: object, replayed: bool) -> None:
    with pytest.raises(EmptyResponseError):
        await _process_unary(body, replayed)


# A direct or a replayed unary body with only one of text, thinking, a tool call, usage or a stop reason -> a success:
# each one alone makes the body a response (a refusal can come with no content). Output tokens, one per word: 1 for
# the text or the thinking, 2 for the tool call's name and arguments, 0 for usage or a stop reason alone.
@pytest.mark.asyncio
@pytest.mark.parametrize("replayed", [False, True], ids=["direct", "replay"])
@pytest.mark.parametrize(
    "body, output_tokens",
    [
        ({"content": [{"type": "text", "text": "hi"}]}, 1),
        ({"content": [{"type": "thinking", "thinking": "hmm"}]}, 1),
        ({"content": [{"type": "tool_use", "id": "t1", "name": "get_weather", "input": {}}]}, 2),
        ({"content": [], "usage": {"input_tokens": 3, "output_tokens": 0}}, 0),
        ({"content": [], "stop_reason": "refusal"}, 0),
    ],
    ids=["text", "thinking", "tool call", "usage", "stop reason"],
)
async def test_unary_body_with_one_kind_of_output_is_a_response(body: object, output_tokens: int, replayed: bool) -> None:
    info = await _process_unary(body, replayed)

    assert info.response_metrics is not None
    assert info.response_metrics.output_tokens == output_tokens
