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
"""TGI client subclass tests: BackendClientSuite run against a transcription of
TGI's wire format (system_fingerprint, empty request ids, role repeated in every
streaming delta, flat {"error", "error_type"} body at 422)."""

import json
from unittest.mock import MagicMock

import pytest
from backend_client_suite import (
    BASE_URI,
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

from inference_perf.apis import StreamedResponseMetrics, TGIGenerateAPIData
from inference_perf.client.modelserver.tgi_client import TGImodelServerClient
from inference_perf.config import APIConfig, APIType

BACKEND = Backend(
    client_cls=TGImodelServerClient,
    completion_response={
        "object": "text_completion",
        "id": "",
        "created": 1750000000,
        "model": MODEL,
        "system_fingerprint": "3.3.4-native",
        "choices": [{"index": 0, "text": COMPLETION_TEXT, "logprobs": None, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 8, "total_tokens": 15},
    },
    chat_response={
        "object": "chat.completion",
        "id": "",
        "created": 1750000000,
        "model": MODEL,
        "system_fingerprint": "3.3.4-native",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": CHAT_TEXT}, "logprobs": None, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19},
    },
    completion_stream=[
        {
            "object": "text_completion",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [{"index": 0, "text": " Paris,", "logprobs": None, "finish_reason": None}],
            "usage": None,
        },
        {
            "object": "text_completion",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [{"index": 0, "text": " the capital", "logprobs": None, "finish_reason": None}],
            "usage": None,
        },
        {
            "object": "text_completion",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [{"index": 0, "text": " of France.", "logprobs": None, "finish_reason": "length"}],
            "usage": None,
        },
        {
            "object": "text_completion",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [],
            "usage": {"prompt_tokens": 7, "completion_tokens": 8, "total_tokens": 15},
        },
    ],
    chat_stream=[
        {
            "object": "chat.completion.chunk",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": None, "finish_reason": None}],
            "usage": None,
        },
        {
            "object": "chat.completion.chunk",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": "The capital"}, "logprobs": None, "finish_reason": None}
            ],
            "usage": None,
        },
        {
            "object": "chat.completion.chunk",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": " of France"}, "logprobs": None, "finish_reason": None}
            ],
            "usage": None,
        },
        {
            "object": "chat.completion.chunk",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": " is Paris."},
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
            "usage": None,
        },
        {
            "object": "chat.completion.chunk",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19},
        },
    ],
    error_status=422,
    error_response={
        "error": "Input validation error: `inputs` tokens + `max_new_tokens` must be <= 4096. "
        "Given: 4031 `inputs` tokens and 200 `max_new_tokens`",
        "error_type": "validation",
    },
    models_response={
        "object": "list",
        "data": [{"id": MODEL, "object": "model", "created": 0, "owned_by": "meta-llama"}],
    },
    expected_supported_apis=[APIType.Completion, APIType.Chat, APIType.TGIGenerate, APIType.KServeV2Infer],
    expected_metric_filters=[],
    queue_metric_name="tgi_queue_size",
)


# COMPLETION_TEXT as the 8 tokens TGI generates for it, the last the special EOS, written from TGI's router
# (router/src/lib.rs: Token, StreamResponse, StreamDetails, Details).
GENERATE_TOKENS = [
    {"id": token_id, "text": text, "logprob": -0.5, "special": text == "</s>"}
    for token_id, text in [
        (12366, " Paris"),
        (11, ","),
        (279, " the"),
        (6864, " capital"),
        (315, " of"),
        (9822, " France"),
        (13, "."),
        (2, "</s>"),
    ]
]
GENERATE_DETAILS = {"finish_reason": "eos_token", "generated_tokens": 8, "seed": None}


# /generate_stream's body for GENERATE_TOKENS: one `data: ` event per token, details on the last, no [DONE].
def generate_stream() -> bytes:
    events = []
    for i, token in enumerate(GENERATE_TOKENS):
        last = i == len(GENERATE_TOKENS) - 1
        event = {
            "index": i + 1,
            "token": token,
            "generated_text": COMPLETION_TEXT if last else None,
            "details": {**GENERATE_DETAILS, "input_length": 7} if last else None,
        }
        events.append("data: " + json.dumps(event) + "\n\n")
    return "".join(events).encode()


class TestTGIClient(BackendClientSuite):
    backend = BACKEND

    # Prompt "The capital of France is", unary -> POST /generate with inputs + parameters and no model field;
    # 7 prompt tokens from the x-prompt-tokens header (not the stub tokenizer's 5), the text's 5 words as the
    # output length, and details' 8 generated tokens as the server's count.
    @pytest.mark.asyncio
    async def test_generate_request(self) -> None:
        client = make_client(self.backend, APIConfig(type=APIType.TGIGenerate, streaming=False))
        body = {"generated_text": COMPLETION_TEXT, "details": {**GENERATE_DETAILS, "prefill": [], "tokens": GENERATE_TOKENS}}
        response = FakeUnaryResponse(json.dumps(body))
        response.headers["x-prompt-tokens"] = "7"
        session = await make_session(client, response)

        await session.process_request(TGIGenerateAPIData(prompt=COMPLETION_PROMPT), stage_id=0, scheduled_time=0.0)

        assert isinstance(session.session, MagicMock)
        call = session.session.post.call_args
        assert call.args[0] == f"{BASE_URI}/generate"
        assert json.loads(call.kwargs["data"]) == {
            "inputs": COMPLETION_PROMPT,
            "parameters": {"max_new_tokens": client.max_completion_tokens, "details": True},
        }
        metric = recorded_metric(client)
        assert metric.error is None
        assert metric.info.request_metrics.text.input_tokens == 7
        assert metric.info.response_metrics.output_tokens == 5
        assert metric.info.response_metrics.server_usage == {"prompt_tokens": 7, "completion_tokens": 8}
        assert metric.info.response_metrics.finish_reason == "eos_token"

    # The same generation streamed -> POST /generate_stream; 8 token events, the EOS included, give 8 token
    # times, the text's 5 words the output length; 7 prompt and 8 completion tokens from the last event's details.
    @pytest.mark.asyncio
    async def test_generate_streaming_request(self) -> None:
        client = make_client(self.backend, APIConfig(type=APIType.TGIGenerate, streaming=True))
        session = await make_session(client, FakeStreamingResponse([generate_stream()]))

        await session.process_request(TGIGenerateAPIData(prompt=COMPLETION_PROMPT), stage_id=0, scheduled_time=0.0)

        assert isinstance(session.session, MagicMock)
        call = session.session.post.call_args
        assert call.args[0] == f"{BASE_URI}/generate_stream"
        metric = recorded_metric(client)
        assert metric.error is None
        assert isinstance(metric.info.response_metrics, StreamedResponseMetrics)
        assert metric.info.request_metrics.text.input_tokens == 7
        assert metric.info.response_metrics.output_tokens == 5
        assert len(metric.info.response_metrics.output_token_times) == 8
        assert metric.info.response_metrics.server_usage == {"prompt_tokens": 7, "completion_tokens": 8}


# server.ignore_eos is true by default. With api.type tgi_generate -> one startup warning that TGI cannot
# generate past the EOS; with completion (TGI's OpenAI route takes ignore_eos) -> none.
@pytest.mark.parametrize("api_type, warned", [(APIType.TGIGenerate, True), (APIType.Completion, False)])
def test_ignore_eos_warning_for_tgi_generate(api_type: APIType, warned: bool, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="inference_perf.client.modelserver.tgi_client"):
        make_client(BACKEND, APIConfig(type=api_type))

    assert any("has no option to generate past" in r.getMessage() for r in caplog.records) is warned
