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
"""Ollama client tests: BackendClientSuite run against a transcription of Ollama's /v1
wire format, plus the native /api/generate and /api/chat routes through the client."""

import json
import logging
from typing import Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest
from backend_client_suite import (
    BASE_URI,
    StubTokenizer,
    CHAT_PROMPT,
    CHAT_TEXT,
    COMPLETION_PROMPT,
    COMPLETION_TEXT,
    MODEL,
    Backend,
    BackendClientSuite,
    FakeStreamingResponse,
    FakeUnaryResponse,
    make_client,
    make_session,
    recorded_metric,
)

from inference_perf.apis import ChatMessage, OllamaChatAPIData, OllamaGenerateAPIData, StreamedResponseMetrics
from inference_perf.client.modelserver.metrics import BaseMetrics
from inference_perf.client.modelserver.ollama_client import OllamaModelServerClient
from inference_perf.config import APIConfig, APIType

CREATED = 1796210340
FINGERPRINT = "fp_ollama"


# One /v1/completions stream chunk as Ollama 0.12.6 sends it: every chunk carries a usage object, all zeros
# until the last one, which has no choices.
def completion_chunk(text: str, finish_reason: Optional[str], usage: Dict[str, int]) -> Dict[str, object]:
    return {
        "id": "cmpl-137",
        "object": "text_completion",
        "created": CREATED,
        "choices": [{"text": text, "index": 0, "finish_reason": finish_reason}],
        "model": MODEL,
        "system_fingerprint": FINGERPRINT,
        "usage": usage,
    }


# One /v1/chat/completions stream chunk as Ollama 0.12.6 sends it: the role repeated in every delta.
def chat_chunk(content: str, finish_reason: Optional[str]) -> Dict[str, object]:
    return {
        "id": "chatcmpl-755",
        "object": "chat.completion.chunk",
        "created": CREATED,
        "model": MODEL,
        "system_fingerprint": FINGERPRINT,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": finish_reason}],
    }


ZERO_USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

# Written from responses of ollama/ollama:0.12.6 serving smollm:135m, with the text replaced by the suite's.
BACKEND = Backend(
    client_cls=OllamaModelServerClient,
    completion_response={
        "id": "cmpl-526",
        "object": "text_completion",
        "created": CREATED,
        "model": MODEL,
        "system_fingerprint": FINGERPRINT,
        "choices": [{"text": COMPLETION_TEXT, "index": 0, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 8, "total_tokens": 15},
    },
    chat_response={
        "id": "chatcmpl-243",
        "object": "chat.completion",
        "created": CREATED,
        "model": MODEL,
        "system_fingerprint": FINGERPRINT,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": CHAT_TEXT}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19},
    },
    completion_stream=[
        completion_chunk(" Paris,", None, ZERO_USAGE),
        completion_chunk(" the capital", None, ZERO_USAGE),
        completion_chunk(" of France.", None, ZERO_USAGE),
        completion_chunk("", "length", ZERO_USAGE),
        {
            **completion_chunk("", None, {"prompt_tokens": 7, "completion_tokens": 8, "total_tokens": 15}),
            "choices": [],
        },
    ],
    chat_stream=[
        chat_chunk("The capital", None),
        chat_chunk(" of France", None),
        chat_chunk(" is Paris.", None),
        chat_chunk("", "stop"),
        {
            **chat_chunk("", None),
            "choices": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19},
        },
    ],
    error_status=404,
    error_response={"error": {"message": f"model '{MODEL}' not found", "type": "api_error", "param": None, "code": None}},
    models_response={"object": "list", "data": [{"id": MODEL, "object": "model", "created": CREATED, "owned_by": "library"}]},
    expected_supported_apis=[APIType.Completion, APIType.Chat, APIType.OllamaGenerate, APIType.OllamaChat],
    expected_metric_filters=[],
    # Ollama exports no Prometheus metrics; test_supported_apis_and_metric_metadata is replaced below.
    queue_metric_name="",
)

# The /api/chat stream for CHAT_TEXT in three lines, then the done line with 12 prompt and 7 completion tokens.
CHAT_LINES: List[Dict[str, object]] = [
    {"model": MODEL, "created_at": "2026-12-02T11:13:35Z", "message": {"role": "assistant", "content": text}, "done": False}
    for text in ("The capital", " of France", " is Paris.")
] + [
    {
        "model": MODEL,
        "created_at": "2026-12-02T11:13:37Z",
        "message": {"role": "assistant", "content": ""},
        "done": True,
        "done_reason": "stop",
        "total_duration": 2458004626,
        "load_duration": 33334000,
        "prompt_eval_count": 12,
        "prompt_eval_duration": 1308177833,
        "eval_count": 7,
        "eval_duration": 1113940418,
    }
]


class TestOllamaClient(BackendClientSuite):
    backend = BACKEND

    # Ollama has no Prometheus metrics: the client lists its four API types and an empty metric set.
    def test_supported_apis_and_metric_metadata(self) -> None:
        client = make_client(self.backend, APIConfig(type=APIType.Completion, streaming=False))

        metadata = client.get_prometheus_metric_metadata()

        assert client.get_supported_apis() == self.backend.expected_supported_apis
        assert type(metadata) is BaseMetrics
        assert list(metadata) == []

    # Prompt "The capital of France is", unary -> POST /api/generate with model, raw prompt, stream false and
    # num_predict; 7 prompt tokens from prompt_eval_count (not the stub tokenizer's 5) and 5 output words.
    @pytest.mark.asyncio
    async def test_generate_request(self) -> None:
        client = make_client(self.backend, APIConfig(type=APIType.OllamaGenerate, streaming=False))
        body = {
            "model": MODEL,
            "created_at": "2026-12-02T11:13:39Z",
            "response": COMPLETION_TEXT,
            "done": True,
            "done_reason": "length",
            "prompt_eval_count": 7,
            "eval_count": 8,
        }
        session = await make_session(client, FakeUnaryResponse(json.dumps(body)))

        await session.process_request(OllamaGenerateAPIData(prompt=COMPLETION_PROMPT), stage_id=0, scheduled_time=0.0)

        assert isinstance(session.session, MagicMock)
        call = session.session.post.call_args
        assert call.args[0] == f"{BASE_URI}/api/generate"
        assert json.loads(call.kwargs["data"]) == {
            "model": MODEL,
            "prompt": COMPLETION_PROMPT,
            "raw": True,
            "stream": False,
            "options": {"num_predict": client.max_completion_tokens},
        }
        metric = recorded_metric(client)
        assert metric.error is None
        assert metric.info.request_metrics.text.input_tokens == 7
        assert metric.info.response_metrics.output_tokens == 5
        assert metric.info.response_metrics.server_usage == {"prompt_tokens": 7, "completion_tokens": 8}
        assert metric.info.response_metrics.finish_reason == "length"
        assert metric.max_tokens == client.max_completion_tokens
        assert metric.ignore_eos is None

    # CHAT_TEXT streamed over /api/chat as NDJSON in 3 lines plus the done line -> 6 output words over 3 content
    # chunks, 12 prompt and 7 completion tokens from the done line, and the raw lines kept as the response.
    @pytest.mark.asyncio
    async def test_chat_streaming_request(self) -> None:
        client = make_client(self.backend, APIConfig(type=APIType.OllamaChat, streaming=True))
        ndjson = "".join(json.dumps(line) + "\n" for line in CHAT_LINES)
        session = await make_session(client, FakeStreamingResponse([ndjson.encode()]))

        data = OllamaChatAPIData(messages=[ChatMessage(role="user", content=CHAT_PROMPT)])
        await session.process_request(data, stage_id=0, scheduled_time=0.0)

        assert isinstance(session.session, MagicMock)
        call = session.session.post.call_args
        assert call.args[0] == f"{BASE_URI}/api/chat"
        sent = json.loads(call.kwargs["data"])
        assert sent["stream"] is True
        assert sent["messages"] == [{"role": "user", "content": CHAT_PROMPT}]
        metric = recorded_metric(client)
        assert metric.error is None
        assert isinstance(metric.info.response_metrics, StreamedResponseMetrics)
        assert metric.info.request_metrics.text.input_tokens == 12
        assert metric.info.response_metrics.output_tokens == 6
        assert len(metric.info.response_metrics.chunk_times) == 3
        assert metric.info.response_metrics.server_usage == {"prompt_tokens": 12, "completion_tokens": 7}
        assert metric.info.response_metrics.finish_reason == "stop"
        assert metric.max_tokens == client.max_completion_tokens
        assert metric.ignore_eos is None
        assert metric.response_data == ndjson


# An Ollama client built with server.ignore_eos true or false and no server to wait for.
def _client_with_ignore_eos(ignore_eos: bool) -> OllamaModelServerClient:
    with (
        patch("inference_perf.client.modelserver.openai_client.CustomTokenizer", StubTokenizer),
        patch("inference_perf.client.modelserver.openai_client.openAIModelServerClient.wait_until_ready"),
    ):
        return OllamaModelServerClient(
            metrics_collector=MagicMock(),
            api_config=APIConfig(type=APIType.OllamaGenerate, streaming=True),
            uri=BASE_URI,
            model_name=MODEL,
            tokenizer_config=None,
            max_tcp_connections=4,
            additional_filters=[],
            ignore_eos=ignore_eos,
        )


# ignore_eos true (the default) -> one warning when the client is built that Ollama may stop before num_predict;
# ignore_eos false -> no warning.
@pytest.mark.parametrize("ignore_eos, warnings", [(True, 1), (False, 0)])
def test_ignore_eos_warns_once_at_construction(ignore_eos: bool, warnings: int, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="inference_perf.client.modelserver.ollama_client"):
        _client_with_ignore_eos(ignore_eos)

    records = [record for record in caplog.records if "ignore_eos" in record.getMessage()]
    assert len(records) == warnings
    assert all("num_predict" in record.getMessage() for record in records)
