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
"""Loopback HTTP tests for the optional SageMaker /invocations route."""

import json
from unittest.mock import MagicMock, patch

import pytest
from aiohttp import test_utils, web
from backend_client_suite import BASE_URI, MODEL, StubTokenizer, recorded_metric, sse_stream

from inference_perf.apis import (
    ChatCompletionAPIData,
    ChatMessage,
    CompletionAPIData,
    EmbeddingsAPIData,
    InferenceAPIData,
    RequestLifecycleMetric,
    StreamedResponseMetrics,
    UnaryResponseMetrics,
)
from inference_perf.client.modelserver.openai_client import openAIModelServerClient
from inference_perf.client.modelserver.sglang_client import SGlangModelServerClient
from inference_perf.client.modelserver.vllm_client import vLLMModelServerClient
from inference_perf.config import APIConfig, APIType, WaitFor


# With no model name, discover it over HTTP. With a pinned name, skip startup requests to the loopback server.
def _client(
    uri: str,
    api: APIConfig,
    model_name: str | None = MODEL,
    *,
    client_cls: type[openAIModelServerClient] = vLLMModelServerClient,
) -> openAIModelServerClient:
    with patch("inference_perf.client.modelserver.openai_client.CustomTokenizer", StubTokenizer):
        return client_cls(
            metrics_collector=MagicMock(),
            api_config=api,
            uri=uri,
            model_name=model_name,
            tokenizer_config=None,
            max_tcp_connections=1,
            additional_filters=[],
            wait_for=WaitFor.NONE if model_name else WaitFor.READY,
        )


# Even with the alias enabled, startup probes /health and then discovers the model at /v1/models.
def test_invocations_keeps_readiness_and_discovery_routes() -> None:
    with patch("inference_perf.client.modelserver.openai_client.requests.get") as get:
        get.return_value.status_code = 200
        get.return_value.json.return_value = {"data": [{"id": MODEL}]}
        client = _client(BASE_URI, APIConfig(type=APIType.Chat, route="/invocations"), model_name=None)

    assert [call.args[0] for call in get.call_args_list] == [f"{BASE_URI}/health", f"{BASE_URI}/v1/models"]
    assert client.model_name == MODEL


async def _send(client: openAIModelServerClient, data: InferenceAPIData) -> RequestLifecycleMetric:
    session = client.new_session()
    try:
        await session.process_request(data, stage_id=0, scheduled_time=0.0)
    finally:
        await session.close()
    metric: RequestLifecycleMetric = recorded_metric(client)
    return metric


# A 404 at the configured alias must fail the request even when the default chat route would succeed.
async def test_invocations_404_does_not_fall_back_to_chat() -> None:
    paths: list[str] = []

    async def handle(request: web.Request) -> web.Response:
        paths.append(request.path)
        if request.path == "/invocations":
            return web.Response(status=404, text="No invocations route")
        return web.json_response({"choices": [{"message": {"content": "Hello back"}}], "usage": {"prompt_tokens": 7}})

    app = web.Application()
    app.router.add_post("/invocations", handle)
    app.router.add_post("/v1/chat/completions", handle)
    async with test_utils.TestServer(app) as server:
        client = _client(str(server.make_url("/")).removesuffix("/"), APIConfig(type=APIType.Chat, route="/invocations"))
        metric = await _send(client, ChatCompletionAPIData(messages=[ChatMessage(role="user", content="Hello")]))

    assert paths == ["/invocations"]
    assert metric.error is not None
    assert metric.error.error_type == "HTTP Error 404"


# Accept one POST at the expected path and return the metric from the real response parser.
async def _post(
    data: InferenceAPIData,
    api: APIConfig,
    expected_body: dict[str, object],
    response: web.Response,
    *,
    expected_path: str = "/invocations",
    base_path: str = "",
    client_cls: type[openAIModelServerClient] = vLLMModelServerClient,
) -> RequestLifecycleMetric:
    bodies: list[object] = []

    # Capture the JSON received on the wire and reply with this API's normal JSON or SSE body.
    async def handle(request: web.Request) -> web.Response:
        bodies.append(await request.json())
        return response

    app = web.Application()
    app.router.add_post(expected_path, handle)
    async with test_utils.TestServer(app) as server:
        uri = str(server.make_url("/")).removesuffix("/") + base_path
        metric = await _send(_client(uri, api, client_cls=client_cls), data)

    assert metric.error is None
    assert bodies == [expected_body]
    assert metric.info.request_metrics.text.input_tokens == 7
    return metric


# A chat POST to /invocations preserves the gateway prefix and reads two tokens from "Hello back".
@pytest.mark.parametrize("client_cls", [vLLMModelServerClient, SGlangModelServerClient])
@pytest.mark.parametrize("base_path, expected_path", [("", "/invocations"), ("/gateway/", "/gateway/invocations")])
async def test_chat_route(client_cls: type[openAIModelServerClient], base_path: str, expected_path: str) -> None:
    metric = await _post(
        ChatCompletionAPIData(messages=[ChatMessage(role="user", content="Hello")]),
        APIConfig(type=APIType.Chat, route="/invocations"),
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 30,
            "ignore_eos": True,
            "stream": False,
        },
        web.json_response({"choices": [{"message": {"content": "Hello back"}}], "usage": {"prompt_tokens": 7}}),
        expected_path=expected_path,
        base_path=base_path,
        client_cls=client_cls,
    )
    assert metric.info.response_metrics is not None
    assert metric.info.response_metrics.output_tokens == 2


# With route omitted or set to /invocations, only the two content deltas count as timed chunks.
# The role and usage add no timestamps.
@pytest.mark.parametrize("use_alias, expected_path", [(False, "/v1/chat/completions"), (True, "/invocations")])
async def test_streaming_chat_route(use_alias: bool, expected_path: str) -> None:
    if use_alias:
        api = APIConfig(type=APIType.Chat, streaming=True, route="/invocations")
    else:
        api = APIConfig(type=APIType.Chat, streaming=True)
    stream = sse_stream(
        [
            {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
            {"choices": [{"delta": {"content": "Hello"}}]},
            {"choices": [{"delta": {"content": " back"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}},
        ]
    )
    metric = await _post(
        ChatCompletionAPIData(messages=[ChatMessage(role="user", content="Hello")]),
        api,
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 30,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        web.Response(text=stream, content_type="text/event-stream"),
        expected_path=expected_path,
    )
    metrics = metric.info.response_metrics
    assert isinstance(metrics, StreamedResponseMetrics)
    assert [json.loads(chunk)["choices"][0]["delta"]["content"] for chunk in metrics.response_chunks] == ["Hello", " back"]
    assert len(metrics.chunk_times) == 2
    assert metrics.output_tokens == 2
    assert metrics.server_usage == {"prompt_tokens": 7, "completion_tokens": 2}


# Both clients send the prompt without stream options and parse the completion text at /invocations.
@pytest.mark.parametrize("client_cls", [vLLMModelServerClient, SGlangModelServerClient])
async def test_completion_route(client_cls: type[openAIModelServerClient]) -> None:
    data = CompletionAPIData(prompt="Hello")
    metric = await _post(
        data,
        APIConfig(type=APIType.Completion, route="/invocations"),
        {"model": MODEL, "prompt": "Hello", "max_tokens": 30, "ignore_eos": True, "stream": False},
        web.json_response({"choices": [{"text": " world"}], "usage": {"prompt_tokens": 7}}),
        client_cls=client_cls,
    )
    assert data.model_response == " world"
    assert isinstance(metric.info.response_metrics, UnaryResponseMetrics)
    assert metric.info.response_metrics.output_tokens == 1


# A streaming completion at /invocations sends the prompt and stream options and reads one token from SSE.
async def test_streaming_completion_route() -> None:
    data = CompletionAPIData(prompt="Hello")
    stream = sse_stream([{"choices": [{"text": " world"}]}, {"choices": [], "usage": {"prompt_tokens": 7}}])
    metric = await _post(
        data,
        APIConfig(type=APIType.Completion, streaming=True, route="/invocations"),
        {
            "model": MODEL,
            "prompt": "Hello",
            "max_tokens": 30,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        web.Response(text=stream, content_type="text/event-stream"),
    )
    assert data.model_response == " world"
    assert isinstance(metric.info.response_metrics, StreamedResponseMetrics)
    assert metric.info.response_metrics.output_tokens == 1
    assert len(metric.info.response_metrics.chunk_times) == 1


# Embedding "Hello" at /invocations sends only embedding fields and records zero output tokens and no vectors.
@pytest.mark.parametrize("client_cls", [vLLMModelServerClient, SGlangModelServerClient])
async def test_embeddings_route(client_cls: type[openAIModelServerClient]) -> None:
    usage = {"prompt_tokens": 7, "total_tokens": 7}
    metric = await _post(
        EmbeddingsAPIData(input="Hello", dimensions=2),
        APIConfig(type=APIType.Embeddings, route="/invocations"),
        {"model": MODEL, "input": "Hello", "dimensions": 2},
        web.json_response({"model": MODEL, "data": [{"embedding": [0.1, 0.2]}], "usage": usage}),
        client_cls=client_cls,
    )
    assert metric.info.response_metrics is not None
    assert metric.info.response_metrics.output_tokens == 0
    assert metric.response_data is not None
    assert json.loads(metric.response_data) == {"model": MODEL, "usage": usage}
