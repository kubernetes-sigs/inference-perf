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
import logging
import random
import re
import ssl
from types import SimpleNamespace
from typing import FrozenSet, Iterator, Sequence

from aiohttp.client_reqrep import ConnectionKey
import pytest
import asyncio
import aiohttp
from typing import Any, Optional, cast
from unittest.mock import AsyncMock, MagicMock
from inference_perf.client.modelserver.openai_client import (
    is_retryable_transport_error,
    openAIModelServerClientSession,
    OpenAIMetrics,
)
from inference_perf.client.modelserver.metrics import Metric, CounterResult
from inference_perf.apis import (
    AnthropicMessagesAPIData,
    ChatCompletionAPIData,
    ChatMessage,
    EmbeddingsAPIData,
    ErrorResponseInfo,
    VLLMGenerativeScoringAPIData,
    InferenceInfo,
    PoolingAPIData,
    PoolingResponseMetrics,
    RerankAPIData,
    SessionLifecycleMetric,
    StreamedResponseMetrics,
)
from inference_perf.apis.anthropic_messages import ANTHROPIC_VERSION
from inference_perf.apis.base import STAGE_TEARDOWN_CANCELLED_ERROR_TYPE
from inference_perf.apis.request_phase import notify_server_request_id, report_server_request_id
from inference_perf.apis.response_errors import EmptyResponseError
from inference_perf.apis.streaming_parser import StreamInterruptedError
from inference_perf.config import APIConfig, APIType
from inference_perf.payloads import RequestMetrics, Text


@pytest.fixture
def mock_client() -> MagicMock:
    client = MagicMock()
    client.uri = "http://test-uri"
    client.api_config = MagicMock()
    client.api_config.headers = {}
    client.api_config.response_format = None
    client.api_config.streaming = False
    client.api_config.clean_tool_schemas = False
    client.api_config.return_token_ids = False
    client.api_config.request_id_header_key = "x-request-id"
    client.tokenizer = MagicMock()
    client.metrics_collector = MagicMock()
    client.cert_path = None
    client.key_path = None
    # Real ints, not MagicMocks: the retry loop does arithmetic on these.
    # Defaults mirror LoadConfig, i.e. retries off.
    client.request_retries = 0
    client.request_retry_backoff_sec = 0.5
    return client


@pytest.fixture
def mock_data() -> MagicMock:
    data = MagicMock()
    data.request_session_id = None
    data.requested_max_tokens.return_value = None
    data.requested_ignore_eos.return_value = None
    data.get_route.return_value = "/test"
    data.process_failure = AsyncMock(return_value=InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=0))))
    data.process_response = AsyncMock(return_value=InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=0))))
    data.to_request_body = AsyncMock(return_value={"mock": "data"})
    return data


@pytest.mark.asyncio
async def test_process_request_timeout(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()

    # Mock the post request context manager to raise a TimeoutError
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(side_effect=asyncio.TimeoutError("Test timeout"))
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)

    # Verify the metric was recorded with the correct ErrorResponseInfo
    mock_client.metrics_collector.record_metric.assert_called_once()
    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert isinstance(metric.error, ErrorResponseInfo)
    assert metric.error.error_type == "TimeoutError"


@pytest.mark.asyncio
async def test_process_request_client_error(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()

    # Mock the post request context manager to raise a ClientError
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(side_effect=aiohttp.ClientError("Test client error"))
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)

    # Verify the metric was recorded with the correct ErrorResponseInfo
    mock_client.metrics_collector.record_metric.assert_called_once()
    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert isinstance(metric.error, ErrorResponseInfo)
    assert metric.error.error_type == "ClientError"


@pytest.mark.asyncio
async def test_process_request_general_exception(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()

    # Mock the post request context manager to raise a generic Exception
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(side_effect=ValueError("Test general error"))
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)

    # Verify the metric was recorded with the correct ErrorResponseInfo
    mock_client.metrics_collector.record_metric.assert_called_once()
    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert isinstance(metric.error, ErrorResponseInfo)
    assert metric.error.error_type == "ValueError"


@pytest.mark.asyncio
async def test_otel_records_output_from_sse_response(mock_client: MagicMock, mock_data: MagicMock) -> None:
    """OTEL metrics should correctly parse SSE streaming response content."""
    from contextlib import contextmanager

    mock_client.api_config.streaming = True
    mock_client.api_config.type = APIType.Chat
    mock_client.api_config.response_format = None
    mock_client.api_key = None
    mock_client.model_name = "test-model"
    mock_client.max_completion_tokens = 30
    mock_client.ignore_eos = True

    # Enable OTEL with a mock span
    mock_span = MagicMock()
    mock_client.otel.enabled = True

    @contextmanager
    def fake_trace(**kwargs):  # type: ignore[no-untyped-def]
        yield mock_span

    mock_client.otel.trace_llm_request = fake_trace

    # Real SSE response content from vLLM (last chunk has both content and finish_reason)
    sse_content = (
        'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1779111798,"model":"test-model","choices":[{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}]}\n\n'
        'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1779111798,"model":"test-model","choices":[{"index":0,"delta":{"content":"Hello"},"logprobs":null,"finish_reason":null}]}\n\n'
        'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1779111798,"model":"test-model","choices":[{"index":0,"delta":{"content":" world"},"logprobs":null,"finish_reason":"length"}]}\n\n'
        "data: [DONE]\n\n"
    )

    mock_data.session_id = None
    mock_data.otel_context = None
    mock_data.messages = None
    mock_data.prompt = None
    mock_data.process_response = AsyncMock(
        return_value=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=5)),
            response_metrics=StreamedResponseMetrics(output_tokens=2, finish_reason="length"),
            extra_info={"raw_response": sse_content},
        )
    )

    # Mock the HTTP response
    mock_response = MagicMock()
    mock_response.status = 200
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(return_value=mock_response)
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)

    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()
    session.session.post.return_value = mock_post_ctx

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)

    # Verify OTEL recorded the full concatenated output from all SSE chunks and finish_reason
    mock_client.otel.record_response_metrics.assert_called_once()
    call_kwargs = mock_client.otel.record_response_metrics.call_args[1]
    response_info = call_kwargs["response_info"]
    assert response_info["output_text"] == "Hello world"
    assert response_info["finish_reason"] == "length"


# A Responses request with tracing on -> the span is a "responses" operation and its output text is the
# text process_response kept, since Responses events carry no chat choices to read it from.
@pytest.mark.asyncio
async def test_otel_records_responses_operation_and_output(mock_client: MagicMock, mock_data: MagicMock) -> None:
    from contextlib import contextmanager

    mock_client.api_config.streaming = True
    mock_client.api_config.type = APIType.Responses
    mock_client.api_key = None
    mock_client.model_name = "test-model"
    mock_client.max_completion_tokens = 30
    mock_client.ignore_eos = True
    mock_client.otel.enabled = True
    trace_kwargs: dict[str, object] = {}

    @contextmanager
    def fake_trace(**kwargs: object) -> Iterator[MagicMock]:
        trace_kwargs.update(kwargs)
        yield MagicMock()

    mock_client.otel.trace_llm_request = fake_trace
    mock_data.session_id = None
    mock_data.otel_context = None
    mock_data.messages = None
    mock_data.prompt = None
    mock_data.process_response = AsyncMock(
        return_value=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=5)),
            response_metrics=StreamedResponseMetrics(output_tokens=2, finish_reason="completed"),
            extra_info={"raw_response": 'data: {"type": "response.completed"}\n\n', "output_text": "Hello world"},
        )
    )
    mock_response = MagicMock()
    mock_response.status = 200
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(return_value=mock_response)
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()
    session.session.post.return_value = mock_post_ctx

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)

    assert trace_kwargs["operation_name"] == "responses"
    response_info = mock_client.otel.record_response_metrics.call_args[1]["response_info"]
    assert response_info["output_text"] == "Hello world"


@pytest.mark.asyncio
async def test_otel_assembles_streaming_tool_call_deltas(mock_client: MagicMock, mock_data: MagicMock) -> None:
    """Streaming tool_call deltas are merged by index into one assistant message.

    A streaming tool call arrives as many `function.arguments` fragments. Recording the
    raw deltas would make gen_ai.output.message a list of fragments -- a different JSON
    shape than the non-streaming branch, which records the server-assembled message dict.
    The fragments below are shaped like real vLLM 0.27.1 output: two parallel tool calls,
    each with its `arguments` split across chunks, and the id/name only on the first chunk.
    """
    from contextlib import contextmanager

    mock_client.api_config.streaming = True
    mock_client.api_config.type = APIType.Chat
    mock_client.api_config.response_format = None
    mock_client.api_key = None
    mock_client.model_name = "test-model"
    mock_client.max_completion_tokens = 30
    mock_client.ignore_eos = True

    mock_span = MagicMock()
    mock_client.otel.enabled = True

    @contextmanager
    def fake_trace(**kwargs):  # type: ignore[no-untyped-def]
        yield mock_span

    mock_client.otel.trace_llm_request = fake_trace

    def chunk(tool_calls: list[dict[str, object]]) -> str:
        body = {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"tool_calls": tool_calls}, "finish_reason": None}]}
        return f"data: {json.dumps(body)}\n\n"

    # Two parallel tool calls; id/name arrive only on the first chunk of each, and the
    # arguments JSON is split across chunks exactly as vLLM emits it.
    sse_content = (
        chunk([{"index": 0, "id": "call_a", "type": "function", "function": {"name": "Glob"}}])
        + chunk([{"index": 0, "function": {"arguments": '{"pattern": "'}}])
        + chunk([{"index": 0, "function": {"arguments": "**/*."}}])
        + chunk([{"index": 0, "function": {"arguments": 'sv"}'}}])
        + chunk([{"index": 1, "id": "call_b", "type": "function", "function": {"name": "Bash"}}])
        + chunk([{"index": 1, "function": {"arguments": '{"command": "ls"}'}}])
        + "data: [DONE]\n\n"
    )

    mock_data.session_id = None
    mock_data.otel_context = None
    mock_data.messages = None
    mock_data.prompt = None
    mock_data.process_response = AsyncMock(
        return_value=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=5)),
            extra_info={"raw_response": sse_content},
        )
    )

    mock_response = MagicMock()
    mock_response.status = 200
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(return_value=mock_response)
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)

    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()
    session.session.post.return_value = mock_post_ctx

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)

    response_info = mock_client.otel.record_response_metrics.call_args[1]["response_info"]
    assembled = json.loads(response_info["output_message"])

    # Same shape as the non-streaming branch: a dict, not a list of raw deltas.
    assert isinstance(assembled, dict)
    assert assembled["role"] == "assistant"
    tool_calls = assembled["tool_calls"]
    assert len(tool_calls) == 2

    # Fragments are concatenated per index, so each arguments string is valid JSON.
    assert tool_calls[0]["id"] == "call_a"
    assert tool_calls[0]["function"]["name"] == "Glob"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"pattern": "**/*.sv"}
    assert tool_calls[1]["id"] == "call_b"
    assert tool_calls[1]["function"]["name"] == "Bash"
    assert json.loads(tool_calls[1]["function"]["arguments"]) == {"command": "ls"}


@pytest.mark.asyncio
async def test_anthropic_messages_request_uses_messages_route_and_headers(mock_client: MagicMock) -> None:
    mock_client.api_config.type = APIType.AnthropicMessages
    mock_client.api_config.streaming = False
    mock_client.api_config.session_id_header_key = None
    mock_client.api_key = "test-key"
    mock_client.model_name = "claude-sonnet"
    mock_client.max_completion_tokens = 128
    mock_client.ignore_eos = True

    data = AnthropicMessagesAPIData(messages=[ChatMessage(role="user", content="hello")])
    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()

    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(side_effect=asyncio.TimeoutError("force exit"))
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(data, stage_id=1, scheduled_time=0.0)

    assert session.session.post.call_args.args[0] == "http://test-uri/v1/messages"
    headers_passed = session.session.post.call_args.kwargs["headers"]
    assert headers_passed["x-api-key"] == "test-key"
    assert headers_passed["anthropic-version"] == ANTHROPIC_VERSION
    assert "Authorization" not in headers_passed
    assert '"ignore_eos"' not in session.session.post.call_args.kwargs["data"]


# Sends a Chat request whose tool schema has "title": "F" and returns the body that went on the wire.
async def _send_chat_with_tool_schema(mock_client: MagicMock, clean: bool) -> dict[str, Any]:
    mock_client.api_config.type = APIType.Chat
    mock_client.api_config.session_id_header_key = None
    mock_client.api_config.clean_tool_schemas = clean
    mock_client.api_key = None
    mock_client.model_name = "m"
    mock_client.max_completion_tokens = 16
    mock_client.ignore_eos = False

    data = ChatCompletionAPIData(
        messages=[ChatMessage(role="user", content="hi")],
        tool_definitions=[{"type": "function", "name": "f", "parameters": {"type": "object", "title": "F"}}],
    )
    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(side_effect=asyncio.TimeoutError("force exit"))
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(data, stage_id=1, scheduled_time=0.0)
    body: dict[str, Any] = json.loads(session.session.post.call_args.kwargs["data"])
    return body


# clean_tool_schemas=False (default): the tool schema {"type": "object", "title": "F"} is sent unchanged.
@pytest.mark.asyncio
async def test_tool_schema_sent_verbatim_by_default(mock_client: MagicMock) -> None:
    body = await _send_chat_with_tool_schema(mock_client, clean=False)
    assert body["tools"][0]["function"]["parameters"] == {"type": "object", "title": "F"}


# clean_tool_schemas=True: "title" is dropped and "properties": {} is added before sending.
@pytest.mark.asyncio
async def test_tool_schema_cleaned_when_enabled(mock_client: MagicMock) -> None:
    body = await _send_chat_with_tool_schema(mock_client, clean=True)
    assert body["tools"][0]["function"]["parameters"] == {"type": "object", "properties": {}}


@pytest.mark.asyncio
async def test_embeddings_request_round_trip(mock_client: MagicMock) -> None:
    mock_client.api_config.type = APIType.Embeddings
    mock_client.api_config.streaming = False
    mock_client.api_config.session_id_header_key = None
    mock_client.api_key = "test-key"
    mock_client.model_name = "embed-model"
    mock_client.max_completion_tokens = 128
    mock_client.ignore_eos = True

    body = {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
        "model": "embed-model",
        "usage": {"prompt_tokens": 4, "total_tokens": 4},
    }
    resp = MagicMock()
    resp.status = 200
    resp.headers = {}
    resp.text = AsyncMock(return_value=json.dumps(body))
    resp.json = AsyncMock(return_value=body)

    data = EmbeddingsAPIData(input=["hello world"])
    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(return_value=resp)
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(data, stage_id=1, scheduled_time=0.0)

    assert session.session.post.call_args.args[0] == "http://test-uri/v1/embeddings"
    assert json.loads(session.session.post.call_args.kwargs["data"]) == {"model": "embed-model", "input": ["hello world"]}
    assert session.session.post.call_args.kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert mock_client.otel.trace_llm_request.call_args.kwargs["operation_name"] == "embeddings"

    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.error is None
    assert metric.info.request_metrics.text.input_tokens == 4
    assert metric.info.response_metrics.output_tokens == 0
    # The vectors are dropped from the stored body; model and usage are kept.
    assert json.loads(metric.response_data) == {
        "model": "embed-model",
        "usage": {"prompt_tokens": 4, "total_tokens": 4},
    }


# A /generative_scoring request scoring two items by label token id 9454 -> POST /generative_scoring with
# model, query, items and label_token_ids, operation "generative_scoring", 21 prompt tokens from usage.
@pytest.mark.asyncio
async def test_generative_scoring_request_round_trip(mock_client: MagicMock) -> None:
    mock_client.api_config.type = APIType.VLLMGenerativeScoring
    mock_client.api_config.streaming = False
    mock_client.api_config.session_id_header_key = None
    mock_client.api_key = None
    mock_client.model_name = "score-model"
    mock_client.max_completion_tokens = 128
    mock_client.ignore_eos = True

    body = {
        "id": "generative-scoring-1",
        "object": "list",
        "created": 1765200000,
        "model": "score-model",
        "data": [{"index": 0, "object": "score", "score": 0.8}, {"index": 1, "object": "score", "score": 0.1}],
        "usage": {"prompt_tokens": 21, "total_tokens": 23, "completion_tokens": 2},
    }
    resp = MagicMock()
    resp.status = 200
    resp.headers = {}
    resp.text = AsyncMock(return_value=json.dumps(body))
    resp.json = AsyncMock(return_value=body)

    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(return_value=resp)
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    data = VLLMGenerativeScoringAPIData(query="Is Paris in France?", items=["Yes.", "No."], label_token_ids=[9454])
    await session.process_request(data, stage_id=1, scheduled_time=0.0)

    assert session.session.post.call_args.args[0] == "http://test-uri/generative_scoring"
    assert json.loads(session.session.post.call_args.kwargs["data"]) == {
        "model": "score-model",
        "query": "Is Paris in France?",
        "items": ["Yes.", "No."],
        "label_token_ids": [9454],
    }
    assert mock_client.otel.trace_llm_request.call_args.kwargs["operation_name"] == "generative_scoring"

    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.error is None
    assert metric.info.request_metrics.text.input_tokens == 21
    assert metric.info.response_metrics.output_tokens == 0


# A /pooling request for "hello world" answered with one token-level output of 3 vectors of 2 values ->
# POST /pooling with model and input, operation "pooling", 4 prompt tokens from usage, vector count 3 and
# size 2, and the stored body cut to model and usage.
@pytest.mark.asyncio
async def test_pooling_request_round_trip(mock_client: MagicMock) -> None:
    mock_client.api_config.type = APIType.Pooling
    mock_client.api_config.streaming = False
    mock_client.api_config.session_id_header_key = None
    mock_client.api_key = None
    mock_client.model_name = "pool-model"
    mock_client.max_completion_tokens = 128
    mock_client.ignore_eos = True

    body = {
        "id": "pool-1",
        "object": "list",
        "created": 1765200000,
        "model": "pool-model",
        "data": [{"index": 0, "object": "pooling", "data": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]}],
        "usage": {"prompt_tokens": 4, "total_tokens": 4, "completion_tokens": 0},
    }
    resp = MagicMock()
    resp.status = 200
    resp.headers = {}
    resp.text = AsyncMock(return_value=json.dumps(body))
    resp.json = AsyncMock(return_value=body)

    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(return_value=resp)
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(PoolingAPIData(input="hello world"), stage_id=1, scheduled_time=0.0)

    assert session.session.post.call_args.args[0] == "http://test-uri/pooling"
    assert json.loads(session.session.post.call_args.kwargs["data"]) == {"model": "pool-model", "input": "hello world"}
    assert mock_client.otel.trace_llm_request.call_args.kwargs["operation_name"] == "pooling"

    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.error is None
    assert metric.info.request_metrics.text.input_tokens == 4
    assert isinstance(metric.info.response_metrics, PoolingResponseMetrics)
    assert (metric.info.response_metrics.vector_count, metric.info.response_metrics.vector_size) == (3, 2)
    assert json.loads(metric.response_data) == {
        "model": "pool-model",
        "usage": {"prompt_tokens": 4, "total_tokens": 4, "completion_tokens": 0},
    }


@pytest.mark.asyncio
async def test_embeddings_error_body_kept_whole(mock_client: MagicMock) -> None:
    mock_client.api_config.type = APIType.Embeddings
    mock_client.api_config.streaming = False
    mock_client.api_config.session_id_header_key = None
    mock_client.model_name = "embed-model"

    error_body = json.dumps({"object": "error", "message": "input too long", "code": 400})
    resp = MagicMock()
    resp.status = 400
    resp.headers = {}
    resp.text = AsyncMock(return_value=error_body)

    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(return_value=resp)
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(EmbeddingsAPIData(input="hello"), stage_id=1, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.error is not None
    assert metric.response_data == error_body


@pytest.mark.asyncio
async def test_embeddings_200_recorded_as_failure_keeps_body(mock_client: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client.api_config.type = APIType.Embeddings
    mock_client.api_config.streaming = False
    mock_client.api_config.session_id_header_key = None
    mock_client.model_name = "embed-model"

    # Stands in for an in-band error check: process_response rejects a 200 error payload.
    monkeypatch.setattr(EmbeddingsAPIData, "process_response", AsyncMock(side_effect=ValueError("in-band error")))
    error_body = json.dumps({"error": {"message": "input too long", "type": "invalid_request_error"}})
    resp = MagicMock()
    resp.status = 200
    resp.headers = {}
    resp.text = AsyncMock(return_value=error_body)

    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(return_value=resp)
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(EmbeddingsAPIData(input="hello"), stage_id=1, scheduled_time=0.0)

    # A 200 recorded as a failure keeps its body, so the error message is not lost.
    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.error is not None
    assert metric.response_data == error_body


@pytest.mark.asyncio
async def test_rerank_request_round_trip(mock_client: MagicMock) -> None:
    mock_client.api_config.type = APIType.Rerank
    mock_client.api_config.streaming = False
    mock_client.api_config.session_id_header_key = None
    mock_client.api_key = "test-key"
    mock_client.model_name = "rerank-model"
    mock_client.max_completion_tokens = 128
    mock_client.ignore_eos = True

    body = {
        "results": [{"index": 0, "relevance_score": 0.9}],
        "usage": {"prompt_tokens": 6, "total_tokens": 6},
    }
    resp = MagicMock()
    resp.status = 200
    resp.headers = {}
    resp.text = AsyncMock(return_value=json.dumps(body))
    resp.json = AsyncMock(return_value=body)

    data = RerankAPIData(query="what is a cat", documents=["a cat is a mammal"])
    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(return_value=resp)
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(data, stage_id=1, scheduled_time=0.0)

    assert session.session.post.call_args.args[0] == "http://test-uri/v1/rerank"
    assert json.loads(session.session.post.call_args.kwargs["data"]) == {
        "model": "rerank-model",
        "query": "what is a cat",
        "documents": ["a cat is a mammal"],
    }
    assert session.session.post.call_args.kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert mock_client.otel.trace_llm_request.call_args.kwargs["operation_name"] == "rerank"

    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.error is None
    assert metric.info.request_metrics.text.input_tokens == 6
    assert metric.info.response_metrics.output_tokens == 0


@pytest.mark.asyncio
async def test_session_id_header_injected_when_both_set(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_data.session_id = "trace0_test_session"
    mock_client.api_config.session_id_header_key = "x-session-id"

    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()

    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(side_effect=asyncio.TimeoutError("force exit"))
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)

    headers_passed = session.session.post.call_args.kwargs["headers"]
    assert "x-session-id" in headers_passed
    assert headers_passed["x-session-id"] == "trace0_test_session"


@pytest.mark.asyncio
@pytest.mark.parametrize("header_key", [None, "x-session-id"])
async def test_child_request_identity_keeps_parent_metrics(
    mock_client: MagicMock, mock_data: MagicMock, header_key: Optional[str]
) -> None:
    mock_data.session_id = "trace0_parent"
    mock_data.request_session_id = "trace0_parent::sa:alpha:s0"
    mock_data.headers = None
    mock_client.api_config.session_id_header_key = header_key

    session = openAIModelServerClientSession(mock_client)
    await session.session.close()
    session.session = MagicMock()
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(side_effect=asyncio.TimeoutError("force exit"))
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)
    headers = session.session.post.call_args.kwargs["headers"]
    if header_key:
        assert headers[header_key] == "trace0_parent::sa:alpha:s0"
    else:
        assert "x-session-id" not in headers
    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.session_id == "trace0_parent"
    assert metric.request_session_id == "trace0_parent::sa:alpha:s0"


@pytest.mark.asyncio
async def test_user_session_id_used_when_session_id_is_none(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_data.session_id = None
    mock_data.user_session_id = "conv_0"
    mock_client.api_config.session_id_header_key = "x-session-id"

    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()

    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(side_effect=asyncio.TimeoutError("force exit"))
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)

    headers_passed = session.session.post.call_args.kwargs["headers"]
    assert headers_passed.get("x-session-id") == "conv_0"


@pytest.mark.asyncio
async def test_session_id_takes_precedence_over_user_session_id(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_data.session_id = "trace0_test_session"
    mock_data.user_session_id = "conv_0"
    mock_client.api_config.session_id_header_key = "x-session-id"

    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()

    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(side_effect=asyncio.TimeoutError("force exit"))
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)

    headers_passed = session.session.post.call_args.kwargs["headers"]
    assert headers_passed.get("x-session-id") == "trace0_test_session"


@pytest.mark.asyncio
async def test_session_id_header_not_injected_when_neither_id_is_set(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_data.session_id = None
    mock_data.user_session_id = None
    mock_client.api_config.session_id_header_key = "x-session-id"

    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()

    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(side_effect=asyncio.TimeoutError("force exit"))
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)

    headers_passed = session.session.post.call_args.kwargs["headers"]
    assert "x-session-id" not in headers_passed


@pytest.mark.asyncio
async def test_session_id_header_not_injected_when_header_key_is_none(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_data.session_id = "trace0_test_session"
    mock_data.user_session_id = "conv_0"
    mock_client.api_config.session_id_header_key = None

    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()

    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(side_effect=asyncio.TimeoutError("force exit"))
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)

    headers_passed = session.session.post.call_args.kwargs["headers"]
    assert "x-session-id" not in headers_passed


def test_openai_metrics_iteration_yields_each_field_once() -> None:
    """Iterating OpenAIMetrics yields (target_field, metric) pairs; named fields take precedence
    over a custom_metrics entry that reuses a named field's key."""

    class FakeMetric(Metric[CounterResult]):
        def __init__(self, name: str) -> None:
            self.metric_name = name

        def get_queries(self, duration: float, filters: str) -> list[str]:
            return []

        def candidate_names(self) -> Sequence[FrozenSet[str]]:
            return (frozenset({self.metric_name}),)

        def parse(self, results: list[Optional[float]]) -> CounterResult:
            return CounterResult()

    metrics = OpenAIMetrics(
        filters=[],
        prompt_tokens=FakeMetric("pt"),
        output_tokens=FakeMetric("ot"),
        requests=FakeMetric("req"),
        request_latency=FakeMetric("lat"),
        queue_length=FakeMetric("q"),
        time_per_output_token=FakeMetric("tpot"),
        custom_metrics={
            "kv_cache_usage": FakeMetric("kv"),
            "prompt_tokens": FakeMetric("custom-pt"),  # collides with the named field
        },
    )

    fields = [field for field, _ in metrics]
    by_field = dict(metrics)

    # Each field appears once, named field wins over the colliding custom entry.
    assert len(fields) == len(set(fields))
    assert set(fields) == {
        "prompt_tokens",
        "output_tokens",
        "requests",
        "request_latency",
        "queue_length",
        "time_per_output_token",
        "kv_cache_usage",
    }
    assert by_field["prompt_tokens"].metric_name == "pt"


@pytest.mark.asyncio
async def test_process_request_success(mock_client: MagicMock, mock_data: MagicMock) -> None:
    """Test process_request with HTTP 200 success."""
    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()

    # Mock the response
    mock_response = MagicMock()
    mock_response.status = 200
    mock_response.text = AsyncMock(return_value="success_response_text")

    # Mock data.process_response
    expected_info = InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=0)))
    mock_data.process_response.return_value = expected_info

    # Mock the post context
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(return_value=mock_response)
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)

    # Verify process_response was called
    mock_data.process_response.assert_called_once_with(
        response=mock_response,
        config=mock_client.api_config,
        tokenizer=mock_client.tokenizer,
        lora_adapter=None,
    )

    # Verify metric was recorded
    mock_client.metrics_collector.record_metric.assert_called_once()
    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.info == expected_info
    assert metric.response_data == "success_response_text"
    assert metric.error is None


def _session_token_test_setup(
    mock_client: MagicMock, mock_data: MagicMock, response_token: str
) -> tuple[openAIModelServerClientSession, MagicMock]:
    """Configure client/data mocks for session token tests and return a client session
    whose mocked POST responds with the given session token header, along with the
    mocked HTTP session for inspecting sent requests."""
    mock_client.otel.enabled = False
    mock_client.api_config.streaming = False
    mock_client.api_config.session_id_header_key = None
    mock_client.api_config.session_token_header_key = "x-session-token"
    mock_data.session_id = "trace0_session0"
    mock_data.headers = None

    session = openAIModelServerClientSession(mock_client)
    mock_http_session = MagicMock()
    session.session = mock_http_session

    mock_response = MagicMock()
    mock_response.status = 200
    mock_response.text = AsyncMock(return_value="{}")
    mock_response.headers = {"x-session-token": response_token}
    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(return_value=mock_response)
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    mock_http_session.post.return_value = mock_post_ctx
    return session, mock_http_session


@pytest.mark.asyncio
async def test_session_token_captured_and_replayed(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session, mock_http_session = _session_token_test_setup(mock_client, mock_data, response_token="encoded-pod-a")

    # First request of the session: no token captured yet, header must be absent.
    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)
    first_headers = mock_http_session.post.call_args.kwargs["headers"]
    assert "x-session-token" not in first_headers

    # Second request of the same session replays the token from the first response.
    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)
    second_headers = mock_http_session.post.call_args.kwargs["headers"]
    assert second_headers["x-session-token"] == "encoded-pod-a"


@pytest.mark.asyncio
async def test_session_token_not_shared_across_sessions(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session, mock_http_session = _session_token_test_setup(mock_client, mock_data, response_token="encoded-pod-a")

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)

    # A different session must not inherit the first session's token.
    mock_data.session_id = "trace0_session1"
    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)
    headers_passed = mock_http_session.post.call_args.kwargs["headers"]
    assert "x-session-token" not in headers_passed


@pytest.mark.asyncio
async def test_session_tokens_isolated_between_parent_and_child_streams(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session, http_session = _session_token_test_setup(mock_client, mock_data, response_token="encoded-pod-a")
    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)
    parent_id = mock_data.session_id

    # New child streams cannot reuse the parent's token, or each other's.
    for suffix in ["::sa:alpha:s0", "::sa:alpha:s1", "::sa:beta:s0"]:
        mock_data.request_session_id = parent_id + suffix
        await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)
        assert "x-session-token" not in http_session.post.call_args.kwargs["headers"]
        await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)
        assert http_session.post.call_args.kwargs["headers"]["x-session-token"] == "encoded-pod-a"

    mock_data.request_session_id = None
    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)
    assert http_session.post.call_args.kwargs["headers"]["x-session-token"] == "encoded-pod-a"
    assert mock_data.session_id == parent_id


@pytest.mark.asyncio
async def test_session_token_not_captured_when_header_key_is_none(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session, mock_http_session = _session_token_test_setup(mock_client, mock_data, response_token="encoded-pod-a")
    mock_client.api_config.session_token_header_key = None

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)
    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)

    headers_passed = mock_http_session.post.call_args.kwargs["headers"]
    assert "x-session-token" not in headers_passed


@pytest.mark.asyncio
async def test_session_token_replayed_for_user_session_id_workloads(mock_client: MagicMock, mock_data: MagicMock) -> None:
    """conversation_replay and shared_prefix carry session identity as user_session_id
    rather than the loadgen-stamped session_id used by trace replay."""
    session, mock_http_session = _session_token_test_setup(mock_client, mock_data, response_token="encoded-pod-a")
    mock_data.session_id = None
    mock_data.user_session_id = "conv_0"

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)
    assert "x-session-token" not in mock_http_session.post.call_args.kwargs["headers"]

    await session.process_request(mock_data, stage_id=1, scheduled_time=0.0)
    assert mock_http_session.post.call_args.kwargs["headers"]["x-session-token"] == "encoded-pod-a"


# --- Bounded retry for transport faults raised before response headers (#777) ---
#
# A replay session is a graph: one dropped connection fails the whole session and
# cancels every event downstream of it. These tests pin the boundary that keeps a retry
# from mixing partial client-side measurements across attempts -- only faults raised
# before a response was established are retried, because anything after a response has
# been established is outside the conservative retry boundary, whether or not a token has
# arrived yet. The boundary is the client's view: nothing was measured on this side, but
# the server may already have received the failed attempt, which is why the retry is
# bounded and backed off.


def _retrying_session(mock_client: MagicMock, retries: int, backoff: float = 0.0) -> openAIModelServerClientSession:
    """A session whose client is configured for `retries` extra attempts."""
    mock_client.request_retries = retries
    mock_client.request_retry_backoff_sec = backoff
    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()
    return session


def _post(session: openAIModelServerClientSession) -> MagicMock:
    """The mocked ``post`` on a session built by ``_retrying_session``.

    ``session.session`` is typed as a real ``ClientSession``, so reach the mock's
    ``side_effect``/``call_count`` through a cast rather than off the typed attribute.
    """
    return cast(MagicMock, cast(MagicMock, session.session).post)


def _failing_ctx(exc: BaseException) -> MagicMock:
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(side_effect=exc)
    ctx.__aexit__ = AsyncMock(return_value=None)
    return ctx


def _ok_ctx() -> MagicMock:
    response = MagicMock()
    response.status = 200
    response.json = AsyncMock(return_value={"choices": [{"text": "ok"}]})
    response.text = AsyncMock(return_value='{"choices": [{"text": "ok"}]}')
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=response)
    ctx.__aexit__ = AsyncMock(return_value=None)
    return ctx


def _error_ctx(status: int = 500) -> MagicMock:
    """A response that completes without raising but carries a failing HTTP status."""
    response = MagicMock()
    response.status = status
    response.json = AsyncMock(return_value={"error": "boom"})
    response.text = AsyncMock(return_value='{"error": "boom"}')
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=response)
    ctx.__aexit__ = AsyncMock(return_value=None)
    return ctx


@pytest.mark.asyncio
async def test_retry_recovers_from_server_disconnect(mock_client: MagicMock, mock_data: MagicMock) -> None:
    """A dropped connection is re-POSTed and the retry's success is what gets reported."""
    session = _retrying_session(mock_client, retries=2)
    # side_effect, not return_value: each attempt needs its own context manager.
    _post(session).side_effect = [_failing_ctx(aiohttp.ServerDisconnectedError()), _ok_ctx()]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    assert _post(session).call_count == 2
    # Exactly one lifecycle metric per logical request, however many attempts it took.
    mock_client.metrics_collector.record_metric.assert_called_once()
    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.error is None
    assert metric.info.retries_attempted == 1
    assert metric.info.retries_recovered is True


@pytest.mark.asyncio
async def test_retries_exhausted_reports_the_transport_error(mock_client: MagicMock, mock_data: MagicMock) -> None:
    """When every attempt drops, the request fails exactly as it does today -- but still
    reports the attempts it burned, so an exhausted retry is not invisible."""
    session = _retrying_session(mock_client, retries=2)
    _post(session).side_effect = [_failing_ctx(aiohttp.ServerDisconnectedError()) for _ in range(3)]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    assert _post(session).call_count == 3  # 1 + request_retries
    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.error is not None
    assert metric.error.error_type == "ServerDisconnectedError"
    assert metric.info.retries_attempted == 2
    assert metric.info.retries_recovered is False


@pytest.mark.asyncio
async def test_no_retry_by_default(mock_client: MagicMock, mock_data: MagicMock) -> None:
    """request_retries defaults to 0, so existing runs' numbers are unchanged."""
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_failing_ctx(aiohttp.ServerDisconnectedError()), _ok_ctx()]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    assert _post(session).call_count == 1
    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.error is not None
    assert metric.info.retries_attempted == 0


@pytest.mark.asyncio
async def test_timeout_is_never_retried(mock_client: MagicMock, mock_data: MagicMock) -> None:
    """ServerTimeoutError inherits from BOTH ClientConnectionError and
    asyncio.TimeoutError. Retrying it would multiply request_timeout by the attempt
    count -- with request_timeout: 900 that turns one stalled event into 45 minutes."""
    session = _retrying_session(mock_client, retries=2)
    _post(session).side_effect = [_failing_ctx(aiohttp.ServerTimeoutError()), _ok_ctx()]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    assert _post(session).call_count == 1
    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.error is not None
    assert metric.info.retries_attempted == 0


def _conn_key(is_ssl: bool) -> ConnectionKey:
    """Just enough of aiohttp's connection key for its exception `__str__` to render.

    Cast rather than constructed: the real ConnectionKey gains fields across aiohttp
    versions, and these doubles only ever reach the host/port/is_ssl reads in the error
    formatting path.
    """
    return cast(
        ConnectionKey,
        SimpleNamespace(host="model.invalid", port=443, is_ssl=is_ssl),
    )


def _cert_error() -> aiohttp.ClientConnectorCertificateError:
    """A rejected server certificate.

    Built through a subclass rather than aiohttp's own constructor, which needs the private
    `ConnectionKey` type: the predicate dispatches on isinstance, so the real class's
    identity is what matters, not how it was raised.
    """

    class _CertError(aiohttp.ClientConnectorCertificateError):
        def __init__(self) -> None:  # noqa: D107 - test double
            # aiohttp's __str__ reads host/port off the connection key, so the error path
            # under test needs more than a bare None here.
            self._conn_key = _conn_key(is_ssl=True)
            self._certificate_error = ssl.SSLCertVerificationError("self-signed certificate")

    return _CertError()


def test_rejected_certificate_is_not_retried() -> None:
    """A rejected certificate is a configuration error: every attempt fails identically, so
    retrying only spends the backoff.

    It reaches the predicate through `ClientOSError` -- the class retried for connection
    resets -- so the family check alone would let it through.
    """
    exc = _cert_error()
    assert isinstance(exc, aiohttp.ClientOSError), "the trap this exclusion exists for"
    assert is_retryable_transport_error(exc) is False


def test_fingerprint_mismatch_is_not_retried() -> None:
    """A pinned-fingerprint mismatch is equally deterministic, and reaches the predicate by
    a different route (ServerConnectionError, not ClientOSError)."""
    exc = aiohttp.ServerFingerprintMismatch(b"\x01", b"\x02", "host", 443)
    assert is_retryable_transport_error(exc) is False


def test_connection_refused_is_still_retried() -> None:
    """The TLS exclusion must not widen into connectivity failures.

    `ClientConnectorError` covers connection-refused and DNS failures, which do recover --
    excluding `ClientConnectorError` broadly would throw away the cases retry exists for.
    """

    class _Refused(aiohttp.ClientConnectorError):
        def __init__(self) -> None:  # noqa: D107 - test double
            self._conn_key = _conn_key(is_ssl=False)
            self._os_error = OSError(111, "Connection refused")

    assert is_retryable_transport_error(_Refused()) is True


@pytest.mark.asyncio
async def test_certificate_error_is_not_retried_end_to_end(mock_client: MagicMock, mock_data: MagicMock) -> None:
    """The exclusion holds through the client: a cert failure POSTs exactly once even with
    retries enabled."""
    session = _retrying_session(mock_client, retries=2)
    _post(session).side_effect = [_failing_ctx(_cert_error()), _ok_ctx(), _ok_ctx()]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    assert _post(session).call_count == 1
    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.error is not None
    assert metric.info.retries_attempted == 0


@pytest.mark.asyncio
async def test_client_os_error_is_retried(mock_client: MagicMock, mock_data: MagicMock) -> None:
    """ClientOSError (a connection reset from the pool) was the second-largest error
    class in the reference run, so it must fall inside the predicate."""
    session = _retrying_session(mock_client, retries=1)
    _post(session).side_effect = [_failing_ctx(aiohttp.ClientOSError(104, "Connection reset by peer")), _ok_ctx()]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    assert _post(session).call_count == 2
    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.error is None
    assert metric.info.retries_recovered is True


@pytest.mark.asyncio
async def test_reported_latency_includes_failed_attempts_and_backoff(
    mock_client: MagicMock, mock_data: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """start_time must NOT be re-stamped per attempt.

    `start_time` is the logical request's dispatch time, not a latency origin. Re-stamping
    it on each attempt would make a retried request report only its final attempt, hiding
    time the workload genuinely spent waiting -- and, worse, it would charge the retry's
    backoff to *scheduling* instead (see the schedule-delay test below). The serving-side
    view is reported separately as `info.retry_wasted_sec`.
    """
    session = _retrying_session(mock_client, retries=1, backoff=10.0)
    _post(session).side_effect = [_failing_ctx(aiohttp.ServerDisconnectedError()), _ok_ctx()]

    # Attempt 1 spans 0->5s, backoff runs to 100s, attempt 2 spans 100->101s.
    ticks = iter([0.0, 5.0, 100.0, 101.0, 101.0, 101.0])
    monkeypatch.setattr("inference_perf.client.modelserver.openai_client.time.perf_counter", lambda: next(ticks))
    # Don't actually sleep out the backoff.
    monkeypatch.setattr("inference_perf.client.modelserver.openai_client.sleep", AsyncMock())

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    # The whole 101s: dispatch -> failed attempt -> backoff -> answering attempt.
    assert metric.start_time == pytest.approx(0.0)
    assert metric.end_time - metric.start_time == pytest.approx(101.0)
    # ...of which 100s was waste: the 5s failed attempt plus the 95s of backoff after it.
    # Reported alongside the full latency above rather than carved out of it.
    assert metric.info.retry_wasted_sec == pytest.approx(100.0)


@pytest.mark.asyncio
async def test_retry_backoff_is_not_charged_to_schedule_delay(
    mock_client: MagicMock, mock_data: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry must not inflate `schedule_delay`.

    The report derives schedule_delay (`start_time - scheduled_time`), send_duration and
    achieved_rate from `start_time`, so re-stamping it per attempt would report a request
    dispatched on time as having waited out its own retry backoff in the queue -- an easy
    regression to miss, because every latency assertion still passes.
    """
    session = _retrying_session(mock_client, retries=1, backoff=10.0)
    _post(session).side_effect = [_failing_ctx(aiohttp.ServerDisconnectedError()), _ok_ctx()]

    ticks = iter([0.0, 5.0, 100.0, 101.0, 101.0, 101.0])
    monkeypatch.setattr("inference_perf.client.modelserver.openai_client.time.perf_counter", lambda: next(ticks))
    monkeypatch.setattr("inference_perf.client.modelserver.openai_client.sleep", AsyncMock())

    # Dispatched exactly when it was scheduled; the 100s of failure + backoff that follow
    # are the request's latency, not queue delay.
    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.start_time - metric.scheduled_time == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_wasted_sec_covers_every_attempt_when_none_recover(
    mock_client: MagicMock, mock_data: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request that never succeeded wasted its ENTIRE life, not just the part before its
    last attempt.

    No attempt answered, so there is no answering attempt to stop the waste clock at and
    the boundary has to be the end of the request. Stopping at the final attempt's start
    under-reports exactly the requests that cost the most, and the smaller number it
    reports reads as plausible rather than as wrong.
    """
    session = _retrying_session(mock_client, retries=1, backoff=5.0)
    _post(session).side_effect = [_failing_ctx(aiohttp.ServerDisconnectedError()) for _ in range(2)]

    # Attempt 1 spans 0->5s, backoff runs to 10s, attempt 2 spans 10->20s and also fails.
    ticks = iter([0.0, 5.0, 10.0, 20.0, 20.0, 20.0, 20.0])
    monkeypatch.setattr("inference_perf.client.modelserver.openai_client.time.perf_counter", lambda: next(ticks))
    monkeypatch.setattr("inference_perf.client.modelserver.openai_client.sleep", AsyncMock())

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.error is not None
    assert metric.info.retries_recovered is False
    # The whole 20s, not the 10s that preceded the final attempt.
    assert metric.info.retry_wasted_sec == pytest.approx(20.0)
    assert metric.info.retry_wasted_sec == pytest.approx(metric.end_time - metric.start_time)


@pytest.mark.asyncio
async def test_otel_reports_wasted_time_when_every_attempt_failed(
    mock_client: MagicMock, mock_data: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The span must carry the retry waste on the failure path too.

    `info` is still None at the OTel call site when every attempt failed, since
    process_failure runs afterwards. Sourcing the attribute from `info` would therefore drop
    it on precisely the requests whose waste is largest, leaving the trace view disagreeing
    with the report.
    """
    session = _retrying_session(mock_client, retries=1, backoff=5.0)
    _post(session).side_effect = [_failing_ctx(aiohttp.ServerDisconnectedError()) for _ in range(2)]

    mock_client.otel.enabled = True
    recorded: dict[str, Any] = {}
    mock_client.otel.record_response_metrics = MagicMock(
        side_effect=lambda **kwargs: recorded.update(kwargs),
    )

    ticks = iter([0.0, 5.0, 10.0, 20.0, 20.0, 20.0, 20.0])
    monkeypatch.setattr("inference_perf.client.modelserver.openai_client.time.perf_counter", lambda: next(ticks))
    monkeypatch.setattr("inference_perf.client.modelserver.openai_client.sleep", AsyncMock())

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    assert recorded.get("error") is not None, "the failure branch should still record the error"
    response_info = recorded.get("response_info")
    assert response_info is not None, "waste was dropped on the failure path"
    # The same number the request metric carries: one calculation, two surfaces.
    assert response_info["retry_wasted_sec"] == pytest.approx(20.0)
    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert response_info["retry_wasted_sec"] == pytest.approx(metric.info.retry_wasted_sec)


@pytest.mark.asyncio
async def test_retry_wasted_sec_absent_without_retry(
    mock_client: MagicMock, mock_data: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request that never retried wasted nothing, and serializes without ANY retry key --
    so a default-config run's per-request JSON is byte-identical to one produced before
    retries existed, rather than gaining a pair of zeros on every entry."""
    session = _retrying_session(mock_client, retries=2)
    _post(session).side_effect = [_ok_ctx()]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.info.retry_wasted_sec is None
    assert metric.info.retries_attempted == 0
    # Serialized shape checked on a clean InferenceInfo: the fixture's info carries
    # MagicMock labels/graph_event_id, which make model_dump warn about unrelated fields.
    dumped = InferenceInfo(request_metrics=RequestMetrics(text=Text())).model_dump()
    for key in ("retry_wasted_sec", "retries_attempted", "retries_recovered"):
        assert key not in dumped, f"{key} leaked into a request that never retried"


def test_retry_fields_present_once_a_request_retried() -> None:
    """Omission is keyed on retries_attempted, so a request that DID retry carries all three
    keys. Without this, a serializer that dropped them unconditionally would look correct."""
    info = InferenceInfo(
        request_metrics=RequestMetrics(text=Text()),
        retries_attempted=2,
        retries_recovered=False,
        retry_wasted_sec=20.0,
    )
    dumped = info.model_dump()
    assert dumped["retries_attempted"] == 2
    assert dumped["retries_recovered"] is False
    assert dumped["retry_wasted_sec"] == 20.0


def test_session_omits_retry_fields_when_nothing_retried() -> None:
    """Same rule on the session rollup: per_session_lifecycle_metrics.json must not gain a
    pair of zeros on every session of a run that hit no transport faults."""
    clean = SessionLifecycleMetric(
        session_id="s1",
        stage_id=0,
        file_path="trace.jsonl",
        start_time=0.0,
        end_time=1.0,
        duration_sec=1.0,
        num_events=1,
        num_events_completed=1,
    ).model_dump()
    assert "retries_attempted" not in clean
    assert "retries_recovered" not in clean

    retried = SessionLifecycleMetric(
        session_id="s2",
        stage_id=0,
        file_path="trace.jsonl",
        start_time=0.0,
        end_time=1.0,
        duration_sec=1.0,
        num_events=1,
        num_events_completed=1,
        retries_attempted=3,
        retries_recovered=1,
    ).model_dump()
    assert retried["retries_attempted"] == 3
    assert retried["retries_recovered"] == 1


@pytest.mark.asyncio
async def test_retry_reduces_failures_without_inflating_request_count(
    mock_client: MagicMock, mock_data: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Statistical guard: at a fixed pre-header fault rate, raising request_retries
    must drive failures down while the number of reported requests stays constant.

    The per-request tests above pin the mechanics of one retry. This one pins the two
    properties a run's numbers depend on, which no single-request test can observe:

    1. Failures fall roughly geometrically -- each extra attempt faults independently.
    2. Exactly one RequestLifecycleMetric is recorded per logical request in every arm.
       If retries ever recorded a metric per attempt, throughput and every latency
       percentile would be silently wrong, and no assertion about a single request
       would catch it.

    Deliberately loose bounds: the fault sequence is seeded so the arms are comparable,
    but this asserts the *shape* of the improvement, not exact counts, so the test does
    not become a tripwire on an unrelated change to attempt ordering.
    """
    monkeypatch.setattr("inference_perf.client.modelserver.openai_client.sleep", AsyncMock())
    n_requests = 300
    fault_rate = 0.2

    async def run_arm(retries: int) -> tuple[int, int, int]:
        session = _retrying_session(mock_client, retries=retries)
        mock_client.metrics_collector.record_metric.reset_mock()
        rng = random.Random(20260907)  # same fault sequence in every arm

        def post(*args: object, **kwargs: object) -> MagicMock:
            if rng.random() < fault_rate:
                return _failing_ctx(aiohttp.ServerDisconnectedError())
            return _ok_ctx()

        _post(session).side_effect = post
        # A fresh InferenceInfo per call: the shared `mock_data` fixture returns one
        # instance via return_value, so every request would otherwise write
        # retries_recovered onto the same object and only the last write would survive.
        mock_data.process_response.side_effect = lambda *a, **k: InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=0))
        )
        mock_data.process_failure.side_effect = lambda *a, **k: InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=0))
        )
        for _ in range(n_requests):
            await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

        metrics = [call[0][0] for call in mock_client.metrics_collector.record_metric.call_args_list]
        failed = sum(1 for m in metrics if m.error is not None)
        recovered = sum(1 for m in metrics if m.info is not None and m.info.retries_recovered)
        return len(metrics), failed, recovered

    recorded_0, failed_0, recovered_0 = await run_arm(0)
    recorded_2, failed_2, recovered_2 = await run_arm(2)

    # One metric per logical request, no matter how many network attempts it took.
    assert recorded_0 == n_requests
    assert recorded_2 == n_requests

    # Retries off: nothing is recovered and the fault rate shows up as failures.
    assert recovered_0 == 0
    assert failed_0 > 0

    # Two extra attempts cut a 20% fault rate to roughly 20%^3, so most failures go away.
    assert failed_2 < failed_0 / 4
    assert recovered_2 > 0


@pytest.mark.asyncio
async def test_recovered_retry_does_not_log_an_error(
    mock_client: MagicMock, mock_data: MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    """A fault that is about to be retried logs a WARNING, not an ERROR with a traceback.

    The except blocks run before the retry decision is known, so logging there would
    stamp ERROR + a full stack trace on every fault the mechanism then silently fixed --
    making a working retry look like a failing run to anyone reading logs or alerting
    on ERROR. The log is deferred until we know we are giving up.
    """
    session = _retrying_session(mock_client, retries=2)
    _post(session).side_effect = [_failing_ctx(aiohttp.ServerDisconnectedError()), _ok_ctx()]

    with caplog.at_level(logging.DEBUG, logger="inference_perf.client.modelserver.openai_client"):
        await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    client_logger = "inference_perf.client.modelserver.openai_client"
    errors = [r for r in caplog.records if r.levelno == logging.ERROR and r.name == client_logger]
    assert errors == []
    assert any("Retrying request after ServerDisconnectedError" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_exhausted_retry_still_logs_an_error(
    mock_client: MagicMock, mock_data: MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    """Deferring the log must not swallow it: a request that really fails still logs
    ERROR with the exception attached, exactly as it did before retries existed."""
    session = _retrying_session(mock_client, retries=1)
    _post(session).side_effect = [_failing_ctx(aiohttp.ServerDisconnectedError()) for _ in range(2)]

    with caplog.at_level(logging.DEBUG, logger="inference_perf.client.modelserver.openai_client"):
        await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    client_logger = "inference_perf.client.modelserver.openai_client"
    errors = [r for r in caplog.records if r.levelno == logging.ERROR and r.name == client_logger]
    assert len(errors) == 1
    assert errors[0].exc_info is not None  # the traceback is still attached


@pytest.mark.asyncio
async def test_retry_ending_in_http_error_is_not_recovered(mock_client: MagicMock, mock_data: MagicMock) -> None:
    """A retry whose final attempt returns a failing status has not recovered anything.

    The transport fault is gone, but the request still failed, so counting it as
    recovered would overstate how many requests the retry actually rescued.
    """
    session = _retrying_session(mock_client, retries=2)
    _post(session).side_effect = [_failing_ctx(aiohttp.ServerDisconnectedError()), _error_ctx(500)]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    assert _post(session).call_count == 2
    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.error is not None
    assert metric.info.retries_attempted == 1
    assert metric.info.retries_recovered is False


# A POST that never returns; the request task is cancelled 50ms in. Expects one
# metric recorded with error type StageTeardownCancelled (not TimeoutError), and the
# cancellation still raised to the caller.
@pytest.mark.asyncio
async def test_process_request_cancelled_in_flight_is_recorded_then_reraised(
    mock_client: MagicMock, mock_data: MagicMock
) -> None:
    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()

    async def hang(*args: Any, **kwargs: Any) -> None:
        await asyncio.sleep(3600)

    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(side_effect=hang)
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    task = asyncio.create_task(session.process_request(mock_data, stage_id=1, scheduled_time=0.0))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    mock_client.metrics_collector.record_metric.assert_called_once()
    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert isinstance(metric.error, ErrorResponseInfo)
    assert metric.error.error_type == STAGE_TEARDOWN_CANCELLED_ERROR_TYPE
    assert metric.error.error_type != "TimeoutError"
    assert "stage_teardown_grace_seconds" in metric.error.error_msg
    assert "not request_timeout" in metric.error.error_msg
    assert metric.stage_id == 1
    mock_data.process_failure.assert_not_called()


# Retries on, first POST fails with a connection reset, and the task is cancelled
# during the backoff sleep. Expects one metric, recorded as StageTeardownCancelled
# rather than as the connection fault that was about to be retried.
@pytest.mark.asyncio
async def test_process_request_cancelled_during_retry_backoff_is_recorded(
    mock_client: MagicMock, mock_data: MagicMock
) -> None:
    mock_client.request_retries = 3
    mock_client.request_retry_backoff_sec = 60.0
    session = openAIModelServerClientSession(mock_client)
    session.session = MagicMock()

    mock_post_ctx = MagicMock()
    mock_post_ctx.__aenter__ = AsyncMock(side_effect=aiohttp.ServerDisconnectedError("reset"))
    mock_post_ctx.__aexit__ = AsyncMock(return_value=None)
    session.session.post.return_value = mock_post_ctx

    task = asyncio.create_task(session.process_request(mock_data, stage_id=0, scheduled_time=0.0))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    mock_client.metrics_collector.record_metric.assert_called_once()
    metric = mock_client.metrics_collector.record_metric.call_args[0][0]
    assert metric.error.error_type == STAGE_TEARDOWN_CANCELLED_ERROR_TYPE
    assert metric.info.retries_attempted == 1


# Stands in for a server that never answers: sleeps an hour, so only a cancel ends it.
async def _hang(*args: Any, **kwargs: Any) -> None:
    await asyncio.sleep(3600)


# Turns OTel on and captures the keyword arguments of the last record_response_metrics
# call into the returned dict, e.g. {"error": "...", "cancelled": True}.
def _capture_otel_record(mock_client: MagicMock) -> dict[str, Any]:
    mock_client.otel.enabled = True
    recorded: dict[str, Any] = {}
    mock_client.otel.record_response_metrics = MagicMock(side_effect=lambda **kwargs: recorded.update(kwargs))
    return recorded


# The POST never returns and the task is cancelled 50ms in, before any response.
# Expects the span recorded with cancelled=True, so its status is left unset, not ERROR.
@pytest.mark.asyncio
async def test_otel_marks_request_cancelled_in_flight(mock_client: MagicMock, mock_data: MagicMock) -> None:
    recorded = _capture_otel_record(mock_client)
    session = _retrying_session(mock_client, retries=0)
    hanging = MagicMock()
    hanging.__aenter__ = AsyncMock(side_effect=_hang)
    hanging.__aexit__ = AsyncMock(return_value=None)
    _post(session).return_value = hanging

    task = asyncio.create_task(session.process_request(mock_data, stage_id=0, scheduled_time=0.0))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert recorded["cancelled"] is True


# A 200 is read, then the task is cancelled 50ms into releasing the connection. Expects the
# span recorded through the answered-request path (response_info set) with cancelled=True.
@pytest.mark.asyncio
async def test_otel_marks_request_cancelled_after_its_response(mock_client: MagicMock, mock_data: MagicMock) -> None:
    recorded = _capture_otel_record(mock_client)
    session = _retrying_session(mock_client, retries=0)
    answered = _ok_ctx()
    answered.__aexit__ = AsyncMock(side_effect=_hang)
    _post(session).return_value = answered

    task = asyncio.create_task(session.process_request(mock_data, stage_id=0, scheduled_time=0.0))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert recorded["response_info"] is not None
    assert recorded["cancelled"] is True


# A connection reset with retries off is a real failure. Expects cancelled=False and the
# error passed through, so the span still ends ERROR.
@pytest.mark.asyncio
async def test_otel_does_not_mark_failed_request_cancelled(mock_client: MagicMock, mock_data: MagicMock) -> None:
    recorded = _capture_otel_record(mock_client)
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_failing_ctx(aiohttp.ServerDisconnectedError())]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    assert recorded["error"] is not None
    assert recorded["cancelled"] is False


# Unary 200 with a custom seconds-unit deadline header attaches request_latency_slo_sec
# (30.0s) while leaving streaming-only ttft_slo_sec and tpot_slo_sec as None.
@pytest.mark.asyncio
async def test_process_request_unary_200_attaches_request_latency_slo(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_client.api_config = APIConfig(
        type=APIType.Completion,
        streaming=False,
        slo_unit="s",
        slo_request_latency_header="x-llm-d-request-timeout-seconds",
        headers={"x-llm-d-request-timeout-seconds": "30"},
    )
    mock_data.headers = None
    session = _retrying_session(mock_client, retries=0)
    _post(session).return_value = _ok_ctx()

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.error is None
    assert metric.request_latency_slo_sec == pytest.approx(30.0)
    assert metric.ttft_slo_sec is None
    assert metric.tpot_slo_sec is None


# Streaming 200 with config TTFT/TPOT/latency headers and a per-request latency override
# attaches all three *_slo_sec values converted from ms to seconds.
@pytest.mark.asyncio
async def test_process_request_streaming_200_attaches_all_slo_thresholds(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_client.api_config = APIConfig(
        type=APIType.Completion,
        streaming=True,
        slo_unit="ms",
        headers={
            "x-slo-ttft-ms": "200",
            "x-slo-tpot-ms": "20",
            "x-slo-request-latency-ms": "5000",
        },
    )
    mock_data.headers = {"x-slo-request-latency-ms": "2500"}
    mock_data.process_response = AsyncMock(
        return_value=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=4)),
            response_metrics=StreamedResponseMetrics(output_tokens=2, output_token_times=[1.0, 1.05]),
        )
    )
    session = _retrying_session(mock_client, retries=0)
    _post(session).return_value = _ok_ctx()

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.error is None
    assert metric.ttft_slo_sec == pytest.approx(0.2)
    assert metric.tpot_slo_sec == pytest.approx(0.02)
    assert metric.request_latency_slo_sec == pytest.approx(2.5)


# Failed unary 504 response still attaches request_latency_slo_sec so an all-failed run
# with only slo_request_latency_header reports submitted_attainment_percentage: 0.0.
@pytest.mark.asyncio
async def test_process_request_failed_504_attaches_request_latency_slo(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_client.api_config = APIConfig(
        type=APIType.Completion,
        streaming=False,
        slo_unit="s",
        slo_request_latency_header="x-llm-d-request-timeout-seconds",
        headers={"x-llm-d-request-timeout-seconds": "15"},
    )
    mock_data.headers = None
    session = _retrying_session(mock_client, retries=0)
    _post(session).return_value = _error_ctx(504)

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.error is not None
    assert metric.error.error_type == "HTTP Error 504"
    assert metric.request_latency_slo_sec == pytest.approx(15.0)
    assert metric.ttft_slo_sec is None
    assert metric.tpot_slo_sec is None


# Failed streaming 504 response attaches ttft_slo_sec, tpot_slo_sec, and
# request_latency_slo_sec so all-failed streaming runs also emit submitted attainment.
@pytest.mark.asyncio
async def test_process_request_failed_504_streaming_attaches_all_slo_thresholds(
    mock_client: MagicMock, mock_data: MagicMock
) -> None:
    mock_client.api_config = APIConfig(
        type=APIType.Completion,
        streaming=True,
        slo_unit="ms",
        headers={
            "x-slo-ttft-ms": "500",
            "x-slo-tpot-ms": "25",
            "x-slo-request-latency-ms": "4000",
        },
    )
    mock_data.headers = None
    session = _retrying_session(mock_client, retries=0)
    _post(session).return_value = _error_ctx(504)

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.error is not None
    assert metric.error.error_type == "HTTP Error 504"
    assert metric.ttft_slo_sec == pytest.approx(0.5)
    assert metric.tpot_slo_sec == pytest.approx(0.025)
    assert metric.request_latency_slo_sec == pytest.approx(4.0)


# Non-finite or non-positive per-request SLO header values ("nan", "inf", "-inf", "-5", "0") are
# rejected with None and a warning instead of serializing NaN or marking every request bad.
# (The same values in api.headers fail when the config loads.)
@pytest.mark.asyncio
@pytest.mark.parametrize("bad_value", ["nan", "inf", "-inf", "-5", "0"])
async def test_process_request_rejects_non_finite_and_non_positive_slo_headers(
    mock_client: MagicMock,
    mock_data: MagicMock,
    caplog: pytest.LogCaptureFixture,
    bad_value: str,
) -> None:
    mock_client.api_config = APIConfig(type=APIType.Completion, streaming=True, slo_unit="ms")
    mock_data.headers = {
        "x-slo-ttft-ms": bad_value,
        "x-slo-tpot-ms": bad_value,
        "x-slo-request-latency-ms": bad_value,
    }
    session = _retrying_session(mock_client, retries=0)
    _post(session).return_value = _ok_ctx()

    with caplog.at_level(logging.WARNING, logger="inference_perf.client.modelserver.openai_client"):
        await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.ttft_slo_sec is None
    assert metric.tpot_slo_sec is None
    assert metric.request_latency_slo_sec is None
    slo_warnings = [r.message for r in caplog.records if "SLO value" in r.message]
    assert slo_warnings == [
        f"Invalid TTFT SLO value: {bad_value}",
        f"Invalid TPOT SLO value: {bad_value}",
        f"Invalid request latency SLO value: {bad_value}",
    ]


# Three requests of one session with the per-request TTFT SLOs "fast", "fast" and "0" -> one warning for
# "fast" and one for "0", and no TTFT SLO on any of the three.
@pytest.mark.asyncio
async def test_process_request_warns_once_per_bad_slo_value(
    mock_client: MagicMock,
    mock_data: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mock_client.api_config = APIConfig(type=APIType.Completion, streaming=True)
    session = _retrying_session(mock_client, retries=0)
    _post(session).return_value = _ok_ctx()

    with caplog.at_level(logging.WARNING, logger="inference_perf.client.modelserver.openai_client"):
        for value in ("fast", "fast", "0"):
            mock_data.headers = {"x-slo-ttft-ms": value}
            await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    slo_warnings = [r.message for r in caplog.records if "SLO value" in r.message]
    assert slo_warnings == ["Invalid TTFT SLO value: fast", "Invalid TTFT SLO value: 0"]
    metrics = [call.args[0] for call in mock_client.metrics_collector.record_metric.call_args_list]
    assert [metric.ttft_slo_sec for metric in metrics] == [None, None, None]


# --- Client-generated request ID (#685) ---


# With request_id_header_key "x-request-id" and a 200 response, the POST carries a
# 32-character hex x-request-id and metric.request_id holds that same value.
@pytest.mark.asyncio
async def test_request_id_sent_and_reported(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_ok_ctx()]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    sent = _post(session).call_args.kwargs["headers"]["x-request-id"]
    assert re.fullmatch(r"[0-9a-f]{32}", sent)
    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.error is None
    assert metric.request_id == sent


# With request_id_header_key "x-benchmark-id", the POST carries the generated ID under
# x-benchmark-id and no x-request-id, and metric.request_id holds that value.
@pytest.mark.asyncio
async def test_request_id_sent_under_the_configured_header(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_client.api_config.request_id_header_key = "x-benchmark-id"
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_ok_ctx()]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    headers = _post(session).call_args.kwargs["headers"]
    assert re.fullmatch(r"[0-9a-f]{32}", headers["x-benchmark-id"])
    assert "x-request-id" not in headers
    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.request_id == headers["x-benchmark-id"]


# A request that times out never gets a response, but metric.request_id still holds
# the x-request-id that was sent.
@pytest.mark.asyncio
async def test_request_id_reported_when_request_times_out(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_failing_ctx(asyncio.TimeoutError())]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    sent = _post(session).call_args.kwargs["headers"]["x-request-id"]
    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.error is not None
    assert metric.error.error_type == "TimeoutError"
    assert metric.request_id == sent


# Two requests sent through the same session carry two different x-request-id values.
@pytest.mark.asyncio
async def test_request_id_differs_between_requests(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_ok_ctx(), _ok_ctx()]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)
    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    first, second = (call.kwargs["headers"]["x-request-id"] for call in _post(session).call_args_list)
    assert first != second


# A dropped connection retried once makes two POSTs; both carry the same x-request-id,
# and metric.request_id holds that one value.
@pytest.mark.asyncio
async def test_request_id_kept_across_retries(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session = _retrying_session(mock_client, retries=1)
    attempts = iter([_failing_ctx(aiohttp.ServerDisconnectedError()), _ok_ctx()])
    sent: list[str] = []

    # Records the ID as each POST is made: the mock keeps the headers dict itself, which a later attempt could change.
    def post(*args: object, headers: dict[str, str], **kwargs: object) -> MagicMock:
        sent.append(headers["x-request-id"])
        return next(attempts)

    _post(session).side_effect = post

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    first, second = sent
    assert first == second
    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.request_id == first


# With request_id_header_key set to None or "", the POST carries no x-request-id
# header and metric.request_id is None.
@pytest.mark.asyncio
@pytest.mark.parametrize("header_key", [None, ""])
async def test_request_id_not_sent_when_header_key_is_empty(
    mock_client: MagicMock, mock_data: MagicMock, header_key: Optional[str]
) -> None:
    mock_client.api_config.request_id_header_key = header_key
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_ok_ctx()]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    headers = _post(session).call_args.kwargs["headers"]
    assert not any(name.lower() == "x-request-id" for name in headers)
    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.request_id is None


# When api.headers already sets X-Request-Id to "fixed-id", the POST carries that header
# once, unchanged, and metric.request_id is "fixed-id".
@pytest.mark.asyncio
async def test_request_id_from_api_headers_is_kept(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_client.api_config = APIConfig(type=APIType.Completion, headers={"X-Request-Id": "fixed-id"})
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_ok_ctx()]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    headers = _post(session).call_args.kwargs["headers"]
    assert [value for name, value in headers.items() if name.lower() == "x-request-id"] == ["fixed-id"]
    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.request_id == "fixed-id"


# When api.headers sets X-Request-Id to " fixed-id ", the POST carries it as set and
# metric.request_id is "fixed-id".
@pytest.mark.asyncio
async def test_request_id_from_api_headers_is_reported_stripped(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_client.api_config = APIConfig(type=APIType.Completion, headers={"X-Request-Id": " fixed-id "})
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_ok_ctx()]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    assert _post(session).call_args.kwargs["headers"]["X-Request-Id"] == " fixed-id "
    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.request_id == "fixed-id"


# With request_id_header_key "" and api.headers setting X-Request-Id to "fixed-id", the
# POST still carries X-Request-Id "fixed-id", but metric.request_id is None.
@pytest.mark.asyncio
async def test_request_id_from_api_headers_sent_but_not_reported_when_header_key_is_empty(
    mock_client: MagicMock, mock_data: MagicMock
) -> None:
    mock_client.api_config = APIConfig(type=APIType.Completion, request_id_header_key="", headers={"X-Request-Id": "fixed-id"})
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_ok_ctx()]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    headers = _post(session).call_args.kwargs["headers"]
    assert [value for name, value in headers.items() if name.lower() == "x-request-id"] == ["fixed-id"]
    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.request_id is None


# When the data's own headers set x-request-id to "trace-42" and the configured key is
# "X-Request-ID", the lowercase header is sent unchanged with no second copy added, and
# metric.request_id is "trace-42".
@pytest.mark.asyncio
async def test_request_id_from_data_headers_is_kept(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_client.api_config = APIConfig(type=APIType.Completion, request_id_header_key="X-Request-ID")
    mock_data.headers = {"x-request-id": "trace-42"}
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_ok_ctx()]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    headers = _post(session).call_args.kwargs["headers"]
    assert [value for name, value in headers.items() if name.lower() == "x-request-id"] == ["trace-42"]
    assert "x-request-id" in headers
    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.request_id == "trace-42"


# When the data's headers set X-Request-Id to "" or "  ", that header is dropped and the POST
# carries one generated 32-character hex x-request-id instead, which metric.request_id holds.
@pytest.mark.parametrize("value", ["", "  "])
@pytest.mark.asyncio
async def test_empty_request_id_from_data_headers_is_replaced(
    mock_client: MagicMock, mock_data: MagicMock, value: str
) -> None:
    mock_client.api_config = APIConfig(type=APIType.Completion)
    mock_data.headers = {"X-Request-Id": value}
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_ok_ctx()]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    headers = _post(session).call_args.kwargs["headers"]
    sent = [value for name, value in headers.items() if name.lower() == "x-request-id"]
    assert len(sent) == 1 and re.fullmatch(r"[0-9a-f]{32}", sent[0])
    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.request_id == sent[0]


# --- Server-reported request ID (#685) ---


# A response with status 200 unless given, `body` as its text and parsed JSON, and
# `headers` as its headers, e.g. _body_ctx('{"id": "chatcmpl-1"}', {"x-request-id": "srv-1"}).
def _body_ctx(body: str, headers: Optional[dict[str, str]] = None, status: int = 200) -> MagicMock:
    response = MagicMock()
    response.status = status
    response.headers = headers or {}
    response.text = AsyncMock(return_value=body)
    response.json = AsyncMock(side_effect=lambda: json.loads(body))
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=response)
    ctx.__aexit__ = AsyncMock(return_value=None)
    return ctx


# A unary 200 whose API parser reports id "chatcmpl-abc" from the body {"id": "chatcmpl-abc"}
# (a stand-in for the real parser) gives metric.server_request_id "chatcmpl-abc", next to the
# generated metric.request_id that was sent as x-request-id.
@pytest.mark.asyncio
async def test_server_request_id_reported_by_the_unary_parser(mock_client: MagicMock, mock_data: MagicMock) -> None:
    # Reports the body's ID the way an API's unary path does, then returns an empty result.
    async def parse(**_: object) -> InferenceInfo:
        report_server_request_id({"id": "chatcmpl-abc"})
        return InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=0)))

    mock_data.process_response = AsyncMock(side_effect=parse)
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx('{"id": "chatcmpl-abc", "choices": [{"text": "ok"}]}')]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.server_request_id == "chatcmpl-abc"
    assert metric.request_id == _post(session).call_args.kwargs["headers"]["x-request-id"]


# A unary 200 recorded as a success whose parser reports nothing, with body {"id": "body-1"} and
# response header x-request-id "srv-7". Expects "srv-7".
@pytest.mark.asyncio
async def test_server_request_id_not_parsed_again_from_a_unary_body(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx('{"id": "body-1"}', {"x-request-id": "srv-7"})]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.error is None
    assert metric.server_request_id == "srv-7"


# A streaming 200 whose parser found no ID and raised EmptyResponseError on the JSON body
# {"id": "chatcmpl-e1", "object": "error"}. Expects that failure with server_request_id
# "chatcmpl-e1".
@pytest.mark.asyncio
async def test_server_request_id_read_from_a_200_recorded_as_a_failure(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_client.api_config.streaming = True
    body = '{"id": "chatcmpl-e1", "object": "error"}'
    mock_data.process_response = AsyncMock(side_effect=EmptyResponseError(body))
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx("")]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.error is not None
    assert metric.error.error_type == "EmptyResponseError"
    assert metric.server_request_id == "chatcmpl-e1"


# A streaming 200 whose parser reports "chatcmpl-s1" (a stand-in for the real parser) and
# whose raw body is {"id": "body-1"}, with response header x-request-id "srv-7". Expects
# metric.server_request_id "chatcmpl-s1".
@pytest.mark.asyncio
async def test_server_request_id_reported_by_the_stream_parser(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_client.api_config.streaming = True

    # Reports chatcmpl-s1 the way the stream parser does, then returns the raw body {"id": "body-1"}.
    async def parse(**_: object) -> InferenceInfo:
        notify_server_request_id("chatcmpl-s1")
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=0)), extra_info={"raw_response": '{"id": "body-1"}'}
        )

    mock_data.process_response = AsyncMock(side_effect=parse)
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx("", {"x-request-id": "srv-7"})]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.server_request_id == "chatcmpl-s1"


# A streaming 200 whose parser reports nothing, whose raw body is the JSON object
# {"id": "body-1"}, with response header x-request-id "srv-7". Expects "srv-7".
@pytest.mark.asyncio
async def test_server_request_id_not_parsed_again_from_a_streamed_body(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_client.api_config.streaming = True
    mock_data.process_response = AsyncMock(
        return_value=InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=0)), extra_info={"raw_response": '{"id": "body-1"}'}
        )
    )
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx("", {"x-request-id": "srv-7"})]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.server_request_id == "srv-7"


# A streaming request answered with HTTP 500 and body {"id": "err-1"}. Expects
# metric.server_request_id "err-1".
@pytest.mark.asyncio
async def test_server_request_id_read_from_an_error_body_when_streaming(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_client.api_config.streaming = True
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx('{"id": "err-1"}', status=500)]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.error is not None
    assert metric.server_request_id == "err-1"


# A stream whose parser reports "chatcmpl-s1" and then breaks with a ClientPayloadError.
# Expects a ClientPayloadError failure whose metric.server_request_id is still "chatcmpl-s1".
@pytest.mark.asyncio
async def test_server_request_id_kept_when_the_stream_breaks(mock_client: MagicMock, mock_data: MagicMock) -> None:
    mock_client.api_config.streaming = True

    # Reports chatcmpl-s1 the way the stream parser does, then breaks like a dropped connection.
    async def parse(**_: object) -> InferenceInfo:
        notify_server_request_id("chatcmpl-s1")
        raise StreamInterruptedError(aiohttp.ClientPayloadError("Response payload is not completed"), "")

    mock_data.process_response = AsyncMock(side_effect=parse)
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx("")]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.error is not None
    assert metric.error.error_type == "ClientPayloadError"
    assert metric.server_request_id == "chatcmpl-s1"


# An HTTP 500 with body {"error": "boom"} and response header x-request-id "srv-7" is
# reported as a failure with metric.server_request_id "srv-7".
@pytest.mark.asyncio
async def test_server_request_id_falls_back_to_response_header(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx('{"error": "boom"}', {"x-request-id": "srv-7"}, status=500)]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.error is not None
    assert metric.error.error_type == "HTTP Error 500"
    assert metric.server_request_id == "srv-7"


# An HTTP 500 with body {"error": "boom"} and response header x-request-id " srv-7 " gives
# metric.server_request_id "srv-7"; a header of only spaces gives None.
@pytest.mark.asyncio
@pytest.mark.parametrize("header, expected", [(" srv-7 ", "srv-7"), ("  ", None)])
async def test_server_request_id_header_is_stripped(
    mock_client: MagicMock, mock_data: MagicMock, header: str, expected: Optional[str]
) -> None:
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx('{"error": "boom"}', {"x-request-id": header}, status=500)]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.server_request_id == expected


# A session request answered HTTP 500, header x-request-id "srv-7", body E {"error": "boom"} or I {"id": "chatcmpl-sess-1"}.
# session_token_header_key x-request-id with E, or X-Request-Id with I, gives None; session_id_header_key X-Request-Id with E
# gives None and x-request-id with I gives "chatcmpl-sess-1"; session_token_header_key "x-session-token" with E gives "srv-7".
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field, key, body, expected",
    [
        ("session_token_header_key", "x-request-id", '{"error": "boom"}', None),
        ("session_token_header_key", "X-Request-Id", '{"id": "chatcmpl-sess-1"}', None),
        ("session_id_header_key", "X-Request-Id", '{"error": "boom"}', None),
        ("session_id_header_key", "x-request-id", '{"id": "chatcmpl-sess-1"}', "chatcmpl-sess-1"),
        ("session_token_header_key", "x-session-token", '{"error": "boom"}', "srv-7"),
    ],
)
async def test_server_request_id_with_a_session_header_named_x_request_id(
    mock_client: MagicMock, mock_data: MagicMock, field: str, key: str, body: str, expected: Optional[str]
) -> None:
    mock_client.api_config = APIConfig(type=APIType.Completion, **{field: key})
    mock_data.request_session_id = "sess-1"
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx(body, {"x-request-id": "srv-7"}, status=500)]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.server_request_id == expected


# An HTTP 500 with body id "chatcmpl-abc" and a response header x-request-id "srv-7" gives
# metric.server_request_id "chatcmpl-abc".
@pytest.mark.asyncio
async def test_server_request_id_prefers_body_over_header(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx('{"id": "chatcmpl-abc"}', {"x-request-id": "srv-7"}, status=500)]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.server_request_id == "chatcmpl-abc"


# An HTTP 500 body with id 42 gives server_request_id "42". Body id true, "  " or null gives None.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body, expected",
    [('{"id": 42}', "42"), ('{"id": true}', None), ('{"id": "  "}', None), ('{"id": null}', None)],
)
async def test_server_request_id_kept_only_when_a_string_or_number(
    mock_client: MagicMock, mock_data: MagicMock, body: str, expected: Optional[str]
) -> None:
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx(body, status=500)]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.server_request_id == expected


# An HTTP 502 whose body is not JSON, "upstream timeout", gives metric.server_request_id None.
@pytest.mark.asyncio
async def test_server_request_id_absent_when_body_is_not_json(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx("upstream timeout", status=502)]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.server_request_id is None


# An HTTP 500 whose body is JSON but not an object (a list, or null) gives
# metric.server_request_id None and still records the request.
@pytest.mark.asyncio
@pytest.mark.parametrize("body", ['[{"index": 0, "score": 0.9}]', "null"])
async def test_server_request_id_absent_when_body_is_not_a_json_object(
    mock_client: MagicMock, mock_data: MagicMock, body: str
) -> None:
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx(body, status=500)]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.server_request_id is None


# An HTTP 500 whose body is 100000 nested "[", too deep for the JSON parser, is still
# recorded as a failure, with metric.server_request_id None.
@pytest.mark.asyncio
async def test_server_request_id_absent_when_body_nests_too_deeply(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx("[" * 100_000, status=500)]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.error is not None
    assert metric.error.error_type == "HTTP Error 500"
    assert metric.server_request_id is None


# A request that times out gives metric.server_request_id None.
@pytest.mark.asyncio
async def test_server_request_id_absent_when_request_times_out(mock_client: MagicMock, mock_data: MagicMock) -> None:
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_failing_ctx(asyncio.TimeoutError())]

    await session.process_request(mock_data, stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.server_request_id is None


# An embeddings response with id "embd-1" gives metric.server_request_id "embd-1", even
# though the stored body keeps only model and usage.
@pytest.mark.asyncio
async def test_server_request_id_kept_when_embeddings_body_is_stripped(mock_client: MagicMock) -> None:
    mock_client.api_config.type = APIType.Embeddings
    mock_client.model_name = "embed-model"
    mock_client.max_completion_tokens = 128
    mock_client.ignore_eos = True
    body = {
        "id": "embd-1",
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
        "model": "embed-model",
        "usage": {"prompt_tokens": 4, "total_tokens": 4},
    }
    session = _retrying_session(mock_client, retries=0)
    _post(session).side_effect = [_body_ctx(json.dumps(body))]

    await session.process_request(EmbeddingsAPIData(input=["hello world"]), stage_id=0, scheduled_time=0.0)

    metric = mock_client.metrics_collector.record_metric.call_args.args[0]
    assert metric.error is None
    assert "id" not in json.loads(metric.response_data)
    assert metric.server_request_id == "embd-1"
