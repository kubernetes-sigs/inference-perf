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

"""Unit tests for api.type responses: request bodies, stream and unary parsing, and errors."""

import json
from collections.abc import AsyncGenerator, Mapping
from unittest.mock import AsyncMock, MagicMock

import pytest

from inference_perf.apis import ChatMessage, ResponsesAPIData, StreamedResponseMetrics
from inference_perf.apis.base import parse_error_message
from inference_perf.apis.response_errors import EmptyResponseError, InBandError
from inference_perf.apis.responses import responses_input_item
from inference_perf.config import APIConfig, APIType, ResponseFormat


# Counts whitespace-separated words, so "a b c" -> 3.
def _mock_tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.count_tokens.side_effect = lambda text, *args, **kwargs: len((text or "").split())
    return tokenizer


# A unary response whose JSON body is `payload`.
def _mock_response(payload: Mapping[str, object]) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=payload)
    return response


# A streamed response that sends each event as one SSE frame (event and data lines).
def _mock_stream_response(events: list[dict[str, object]]) -> MagicMock:
    response = MagicMock()
    content = MagicMock()
    response.content = content

    async def mock_iter_any() -> AsyncGenerator[bytes, None]:
        for event in events:
            yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()

    content.iter_any = mock_iter_any
    return response


# The terminal response.<status> event, whose response object carries `fields`.
def _completed(status: str = "completed", **fields: object) -> dict[str, object]:
    response = {"id": "resp_1", "object": "response", "status": status, "output": [], **fields}
    return {"type": f"response.{status}", "response": response}


STREAMING = APIConfig(type=APIType.Responses, streaming=True)
UNARY = APIConfig(type=APIType.Responses, streaming=False)


# A system and a user message, request max 0 -> one message item each, the client's
# max_tokens as max_output_tokens, store false, and the budget read back from the body.
async def test_responses_request_body_is_stateless() -> None:
    data = ResponsesAPIData(
        messages=[ChatMessage(role="system", content="be brief"), ChatMessage(role="user", content="hello")]
    )

    body = await data.to_request_body(effective_model_name="m", max_tokens=64, ignore_eos=True, streaming=True)

    assert data.get_route() == "/v1/responses"
    assert body == {
        "model": "m",
        "input": [
            {"type": "message", "role": "system", "content": "be brief"},
            {"type": "message", "role": "user", "content": "hello"},
        ],
        "max_output_tokens": 64,
        "ignore_eos": True,
        "stream": True,
        "store": False,
    }
    assert data.requested_max_tokens(body) == 64
    assert data.requested_ignore_eos(body) is True


# Earlier assistant turns given as content parts -> output_text parts; user parts -> input_text.
def test_responses_input_item_text_parts() -> None:
    user = ChatMessage(role="user", content=[{"type": "text", "text": "hi"}])
    assistant = ChatMessage(role="assistant", content=[{"type": "text", "text": "hello"}])

    assert responses_input_item(user)["content"] == [{"type": "input_text", "text": "hi"}]
    assert responses_input_item(assistant)["content"] == [{"type": "output_text", "text": "hello"}]


# A tool result or an image part -> ValueError instead of a body the server would misread.
def test_responses_input_item_refuses_tool_and_image_content() -> None:
    with pytest.raises(ValueError, match="tool calls or tool results"):
        responses_input_item(ChatMessage(role="tool", content="42", tool_call_id="call_1"))
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    with pytest.raises(ValueError, match="'image_url' content part"):
        responses_input_item(ChatMessage(role="user", content=[image]))


# Text and reasoning deltas, then response.completed with usage -> output text from the
# text deltas only, usage and status from the terminal event, input tokens from usage.
async def test_responses_streaming_reads_usage_and_status_from_completed_event() -> None:
    data = ResponsesAPIData(messages=[ChatMessage(role="user", content="hello there")])
    usage = {"input_tokens": 7, "output_tokens": 5, "total_tokens": 12}
    response = _mock_stream_response(
        [
            {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress", "usage": None}},
            {"type": "response.reasoning_text.delta", "item_id": "rs_1", "delta": "think"},
            {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "hello"},
            {"type": "response.output_text.delta", "item_id": "msg_1", "delta": " back"},
            {"type": "response.output_text.done", "item_id": "msg_1", "text": "hello back"},
            _completed(usage=usage),
        ]
    )

    info = await data.process_response(response=response, config=STREAMING, tokenizer=_mock_tokenizer())

    assert info.request_metrics.text.input_tokens == 7
    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    # Client count of "think" + "hello back", not the server's output_tokens.
    assert info.response_metrics.output_tokens == 3
    assert info.response_metrics.server_usage == usage
    assert info.response_metrics.finish_reason == "completed"
    assert info.extra_info["output_text"] == "hello back"
    assert len(info.response_metrics.chunk_times) == 2
    assert len(info.response_metrics.reasoning_chunk_times) == 1
    assert len(info.response_metrics.output_token_times) == 3


# response.incomplete for the output budget -> finish_reason is the incomplete reason.
async def test_responses_streaming_incomplete_reports_reason() -> None:
    data = ResponsesAPIData(messages=[ChatMessage(role="user", content="hello")])
    response = _mock_stream_response(
        [
            {"type": "response.output_text.delta", "delta": "partial"},
            _completed("incomplete", incomplete_details={"reason": "max_output_tokens"}, usage={"input_tokens": 1}),
        ]
    )

    info = await data.process_response(response=response, config=STREAMING, tokenizer=_mock_tokenizer())

    assert info.response_metrics is not None
    assert info.response_metrics.finish_reason == "max_output_tokens"


# response.created, as vLLM sends it first, then text and no terminal event -> input tokens
# fall back to the client count and no finish reason: response.created is not terminal.
async def test_responses_streaming_without_usage_counts_prompt() -> None:
    data = ResponsesAPIData(messages=[ChatMessage(role="user", content="one two three")])
    response = _mock_stream_response(
        [
            {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress", "usage": None}},
            {"type": "response.output_text.delta", "delta": "ok"},
        ]
    )

    info = await data.process_response(response=response, config=STREAMING, tokenizer=_mock_tokenizer())

    assert info.request_metrics.text.input_tokens == 3
    assert info.response_metrics is not None
    assert info.response_metrics.server_usage is None
    assert info.response_metrics.finish_reason is None


# An error event or a response.failed event on a 200 stream -> InBandError, not a success.
@pytest.mark.parametrize(
    "event",
    [
        {"type": "error", "code": "server_error", "message": "boom", "param": None},
        _completed("failed", error={"code": "server_error", "message": "boom"}),
    ],
)
async def test_responses_streaming_error_events_raise(event: dict[str, object]) -> None:
    data = ResponsesAPIData(messages=[ChatMessage(role="user", content="hello")])
    response = _mock_stream_response([{"type": "response.output_text.delta", "delta": "a"}, event])

    with pytest.raises(InBandError, match="boom"):
        await data.process_response(response=response, config=STREAMING, tokenizer=_mock_tokenizer())


# A response.failed event -> the error text is the response object, so its error message is found.
async def test_responses_streaming_failed_event_reports_the_response_error() -> None:
    data = ResponsesAPIData(messages=[ChatMessage(role="user", content="hello")])
    event = _completed("failed", error={"code": "server_error", "message": "boom"})
    response = _mock_stream_response([event])

    with pytest.raises(InBandError) as raised:
        await data.process_response(response=response, config=STREAMING, tokenizer=_mock_tokenizer())

    assert parse_error_message(str(raised.value)) == "boom"


# Each of text, reasoning and a terminal usage alone makes a stream a success.
@pytest.mark.parametrize(
    "events",
    [
        [{"type": "response.output_text.delta", "delta": "hi"}],
        [{"type": "response.reasoning_text.delta", "delta": "think"}],
        [_completed(usage={"input_tokens": 2, "output_tokens": 0})],
    ],
    ids=["text only", "reasoning only", "usage only"],
)
async def test_responses_streaming_any_one_of_text_reasoning_or_usage_succeeds(events: list[dict[str, object]]) -> None:
    data = ResponsesAPIData(messages=[ChatMessage(role="user", content="hello")])

    info = await data.process_response(response=_mock_stream_response(events), config=STREAMING, tokenizer=_mock_tokenizer())

    assert info.response_metrics is not None


# A stream with no text and no usage -> EmptyResponseError.
async def test_responses_streaming_empty_raises() -> None:
    data = ResponsesAPIData(messages=[ChatMessage(role="user", content="hello")])
    response = _mock_stream_response([{"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}}])

    with pytest.raises(EmptyResponseError):
        await data.process_response(response=response, config=STREAMING, tokenizer=_mock_tokenizer())


# A unary body with a reasoning item and a message item -> text from output_text parts,
# reasoning counted as output, usage and status from the body.
async def test_responses_unary_reads_output_items() -> None:
    data = ResponsesAPIData(messages=[ChatMessage(role="user", content="hello")])
    body = {
        "id": "resp_1",
        "object": "response",
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "output": [
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "let me think"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hi there"}]},
        ],
        "usage": {"input_tokens": 4, "output_tokens": 6},
    }

    info = await data.process_response(response=_mock_response(body), config=UNARY, tokenizer=_mock_tokenizer())

    assert info.request_metrics.text.input_tokens == 4
    assert info.response_metrics is not None
    assert info.response_metrics.output_tokens == 5
    assert info.response_metrics.server_usage == {"input_tokens": 4, "output_tokens": 6}
    assert info.response_metrics.finish_reason == "completed"
    assert info.extra_info["output_text"] == "hi there"


# A unary body whose status is failed, or that carries a top-level error -> InBandError.
@pytest.mark.parametrize(
    "body",
    [
        {"object": "response", "status": "failed", "error": None, "output": []},
        {"error": {"message": "model not found", "type": "NotFoundError", "code": 404}},
    ],
)
async def test_responses_unary_failed_raises(body: dict[str, object]) -> None:
    data = ResponsesAPIData(messages=[ChatMessage(role="user", content="hello")])

    with pytest.raises(InBandError):
        await data.process_response(response=_mock_response(body), config=UNARY, tokenizer=_mock_tokenizer())


# Each of output_text, reasoning and usage alone makes a unary body a success.
@pytest.mark.parametrize(
    "fields",
    [
        {"output": [{"type": "message", "content": [{"type": "output_text", "text": "hi"}]}]},
        {"output": [{"type": "reasoning", "content": [{"type": "reasoning_text", "text": "think"}]}]},
        {"output": [], "usage": {"input_tokens": 2, "output_tokens": 0}},
    ],
    ids=["text only", "reasoning only", "usage only"],
)
async def test_responses_unary_any_one_of_text_reasoning_or_usage_succeeds(fields: dict[str, object]) -> None:
    data = ResponsesAPIData(messages=[ChatMessage(role="user", content="hello")])
    body = {"object": "response", "status": "completed", **fields}

    info = await data.process_response(response=_mock_response(body), config=UNARY, tokenizer=_mock_tokenizer())

    assert info.response_metrics is not None


# A unary body with no output and no usage -> EmptyResponseError.
async def test_responses_unary_empty_raises() -> None:
    data = ResponsesAPIData(messages=[ChatMessage(role="user", content="hello")])

    with pytest.raises(EmptyResponseError):
        await data.process_response(
            response=_mock_response({"object": "response", "status": "completed", "output": []}),
            config=UNARY,
            tokenizer=_mock_tokenizer(),
        )


# response_format with api.type responses -> config error (Responses takes text.format).
def test_responses_rejects_response_format() -> None:
    with pytest.raises(ValueError, match="response_format is not supported for the responses API"):
        APIConfig(type=APIType.Responses, response_format=ResponseFormat(json_schema={"type": "object"}))
