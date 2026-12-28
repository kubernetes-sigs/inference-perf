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
"""vLLM client subclass tests: BackendClientSuite run against a transcription
of vLLM's wire format (stop_reason/prompt_logprobs in every choice)."""

import json
from unittest.mock import MagicMock, patch

import pytest
from backend_client_suite import (
    BASE_URI,
    CHAT_TEXT,
    COMPLETION_TEXT,
    MODEL,
    Backend,
    BackendClientSuite,
    FakeStreamingResponse,
    FakeUnaryResponse,
    make_client,
    make_session,
    recorded_metric,
    sse_stream,
)

from inference_perf.apis import ClassifyAPIData, StreamedResponseMetrics, VLLMGenerateAPIData
from inference_perf.client.modelserver.vllm_client import vLLMModelServerClient
from inference_perf.config import APIConfig, APIType

BACKEND = Backend(
    client_cls=vLLMModelServerClient,
    completion_response={
        "id": "cmpl-b0f5a3c0e4b94b2f9a2d7c8e1f6a5d43",
        "object": "text_completion",
        "created": 1750000000,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "text": COMPLETION_TEXT,
                "logprobs": None,
                "finish_reason": "length",
                "stop_reason": None,
                "prompt_logprobs": None,
            }
        ],
        "usage": {"prompt_tokens": 7, "total_tokens": 15, "completion_tokens": 8, "prompt_tokens_details": None},
    },
    chat_response={
        "id": "chatcmpl-3c1a9f7e2b3d4e5f8a7b6c5d4e3f2a1b",
        "object": "chat.completion",
        "created": 1750000000,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "reasoning_content": None, "content": CHAT_TEXT, "tool_calls": []},
                "logprobs": None,
                "finish_reason": "stop",
                "stop_reason": None,
            }
        ],
        "usage": {"prompt_tokens": 12, "total_tokens": 19, "completion_tokens": 7, "prompt_tokens_details": None},
        "prompt_logprobs": None,
    },
    completion_stream=[
        {
            "id": "cmpl-b0f5a3c0e4b94b2f9a2d7c8e1f6a5d43",
            "object": "text_completion",
            "created": 1750000000,
            "model": MODEL,
            "choices": [{"index": 0, "text": " Paris,", "logprobs": None, "finish_reason": None, "stop_reason": None}],
            "usage": None,
        },
        {
            "id": "cmpl-b0f5a3c0e4b94b2f9a2d7c8e1f6a5d43",
            "object": "text_completion",
            "created": 1750000000,
            "model": MODEL,
            "choices": [{"index": 0, "text": " the capital", "logprobs": None, "finish_reason": None, "stop_reason": None}],
            "usage": None,
        },
        {
            "id": "cmpl-b0f5a3c0e4b94b2f9a2d7c8e1f6a5d43",
            "object": "text_completion",
            "created": 1750000000,
            "model": MODEL,
            "choices": [{"index": 0, "text": " of France.", "logprobs": None, "finish_reason": "length", "stop_reason": None}],
            "usage": None,
        },
        {
            "id": "cmpl-b0f5a3c0e4b94b2f9a2d7c8e1f6a5d43",
            "object": "text_completion",
            "created": 1750000000,
            "model": MODEL,
            "choices": [],
            "usage": {"prompt_tokens": 7, "total_tokens": 15, "completion_tokens": 8},
        },
    ],
    chat_stream=[
        {
            "id": "chatcmpl-3c1a9f7e2b3d4e5f8a7b6c5d4e3f2a1b",
            "object": "chat.completion.chunk",
            "created": 1750000000,
            "model": MODEL,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": None, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-3c1a9f7e2b3d4e5f8a7b6c5d4e3f2a1b",
            "object": "chat.completion.chunk",
            "created": 1750000000,
            "model": MODEL,
            "choices": [{"index": 0, "delta": {"content": "The capital"}, "logprobs": None, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-3c1a9f7e2b3d4e5f8a7b6c5d4e3f2a1b",
            "object": "chat.completion.chunk",
            "created": 1750000000,
            "model": MODEL,
            "choices": [{"index": 0, "delta": {"content": " of France"}, "logprobs": None, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-3c1a9f7e2b3d4e5f8a7b6c5d4e3f2a1b",
            "object": "chat.completion.chunk",
            "created": 1750000000,
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": " is Paris."},
                    "logprobs": None,
                    "finish_reason": "stop",
                    "stop_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-3c1a9f7e2b3d4e5f8a7b6c5d4e3f2a1b",
            "object": "chat.completion.chunk",
            "created": 1750000000,
            "model": MODEL,
            "choices": [],
            "usage": {"prompt_tokens": 12, "total_tokens": 19, "completion_tokens": 7},
        },
    ],
    error_status=400,
    error_response={
        "object": "error",
        "message": "This model's maximum context length is 4096 tokens. However, you requested 4231 tokens "
        "(4031 in the messages, 200 in the completion). Please reduce the length of the messages or completion.",
        "type": "BadRequestError",
        "param": None,
        "code": 400,
    },
    models_response={
        "object": "list",
        "data": [
            {
                "id": MODEL,
                "object": "model",
                "created": 1750000000,
                "owned_by": "vllm",
                "root": MODEL,
                "parent": None,
                "max_model_len": 131072,
                "permission": [
                    {
                        "id": "modelperm-33f8d4a2b1c04e5f9a6b7c8d9e0f1a2b",
                        "object": "model_permission",
                        "created": 1750000000,
                        "allow_create_engine": False,
                        "allow_sampling": True,
                        "allow_logprobs": True,
                        "allow_search_indices": False,
                        "allow_view": True,
                        "allow_fine_tuning": False,
                        "organization": "*",
                        "group": None,
                        "is_blocking": False,
                    }
                ],
            }
        ],
    },
    expected_supported_apis=[
        APIType.Completion,
        APIType.Chat,
        APIType.AnthropicMessages,
        APIType.Responses,
        APIType.Embeddings,
        APIType.Classify,
        APIType.Rerank,
        APIType.AudioTranscription,
        APIType.AudioTranslation,
        APIType.VLLMGenerate,
        APIType.VLLMGenerativeScoring,
        APIType.Pooling,
    ],
    expected_metric_filters=[f"model_name='{MODEL}'"],
    queue_metric_name="vllm:num_requests_waiting",
)


# The prompt of the /inference/v1/generate requests below, as 7 token ids.
GENERATE_PROMPT_IDS = [128000, 791, 6864, 315, 9822, 374, 220]
# The 8 ids the server generates, streamed in three chunks of 3, 3 and 2.
GENERATE_PIECES = [[12366, 11, 279], [6864, 315, 9822], [13, 128009]]
GENERATE_USAGE = {"prompt_tokens": 7, "total_tokens": 15, "completion_tokens": 8}


# One choice of a /inference/v1/generate response, written from GenerateTokensChoice and
# GenerateTokensStreamChoice in vLLM's scale_out/token_in_token_out/protocol.py: token ids and no text.
def generate_choice(token_ids: list[int], finish_reason: str | None) -> dict[str, object]:
    return {
        "index": 0,
        "finish_reason": finish_reason,
        "stop_reason": None,
        "token_ids": token_ids,
        "routed_experts": None,
        "sampling_mask": None,
        "weight_versions": None,
        "aux_objects": None,
        "logprobs": None,
    }


# vLLM's unary /inference/v1/generate body for the 8 generated ids, written from GenerateTokensResponse.
GENERATE_RESPONSE = {
    "request_id": "generate-tokens-7d4c1f0a9b2e4c6d8e3f5a1b0c9d8e7f",
    "model": MODEL,
    "created": 1750000000,
    "usage": {**GENERATE_USAGE, "completion_tokens_details": None},
    "prompt_logprobs": None,
    "prompt_token_id_logprobs": None,
    "prompt_token_ids": None,
    "mm_placeholders": None,
    "mm_hashes": None,
    "metrics": None,
    "kv_transfer_params": None,
    "ec_transfer_params": None,
    "output_mode": "tokens",
    "choices": [generate_choice([token_id for piece in GENERATE_PIECES for token_id in piece], "length")],
}


# The /inference/v1/generate stream for GENERATE_PIECES: one chunk per piece with "usage": null and
# finish_reason on the last, then the usage chunk with no choices that stream_options.include_usage asks for.
def generate_stream() -> list[dict[str, object]]:
    request_id = GENERATE_RESPONSE["request_id"]
    chunks: list[dict[str, object]] = [
        {
            "request_id": request_id,
            "usage": None,
            "output_mode": "tokens",
            "choices": [generate_choice(piece, "length" if piece is GENERATE_PIECES[-1] else None)],
        }
        for piece in GENERATE_PIECES
    ]
    chunks.append({"request_id": request_id, "usage": GENERATE_USAGE, "output_mode": "tokens", "choices": []})
    return chunks


class TestVLLMClient(BackendClientSuite):
    backend = BACKEND

    # A single text goes to /classify with the classify trace operation. As in vLLM 0.33.0,
    # the response contains one winning label and a completion token count of zero.
    async def test_classify_request(self) -> None:
        client = make_client(self.backend, APIConfig(type=APIType.Classify))
        body = {
            "id": "classify-123",
            "object": "list",
            "model": MODEL,
            "created": 1750000000,
            "data": [{"index": 0, "label": "positive", "probs": [0.1, 0.9], "num_classes": 2}],
            "usage": {"prompt_tokens": 5, "total_tokens": 5, "completion_tokens": 0},
        }
        session = await make_session(client, FakeUnaryResponse(json.dumps(body)))

        with patch.object(client.otel, "trace_llm_request", wraps=client.otel.trace_llm_request) as trace:
            await session.process_request(ClassifyAPIData(input="Great book"), stage_id=0, scheduled_time=0.0)

        assert trace.call_args.kwargs["operation_name"] == "classify"
        assert isinstance(session.session, MagicMock)
        call = session.session.post.call_args
        assert call.args[0] == f"{BASE_URI}/classify"
        assert json.loads(call.kwargs["data"]) == {"model": MODEL, "input": "Great book"}
        metric = recorded_metric(client)
        assert metric.error is None
        assert metric.max_tokens is None
        assert metric.ignore_eos is None
        assert metric.info.input_tokens == 5
        assert metric.info.extra_info["classification_labels"] == ["positive"]
        assert metric.info.response_metrics.output_tokens == 0

    # An error body with HTTP 400 or disguised as HTTP 200 is recorded in full as a failed request.
    @pytest.mark.parametrize(("status", "error_type"), [(400, "HTTP Error 400"), (200, "InBandError")])
    async def test_classify_error(self, status: int, error_type: str) -> None:
        client = make_client(self.backend, APIConfig(type=APIType.Classify))
        body = json.dumps({"error": {"message": "Invalid input", "code": 400}})
        session = await make_session(client, FakeUnaryResponse(body, status))

        await session.process_request(ClassifyAPIData(input="text"), stage_id=0, scheduled_time=0.0)

        metric = recorded_metric(client)
        assert metric.error.error_type == error_type
        assert metric.response_data == body
        assert metric.info.response_metrics is None

    # 7 prompt ids, unary -> POST /inference/v1/generate with the ids, the model and sampling_params;
    # 7 prompt tokens from usage and 8 output tokens, one per returned id.
    @pytest.mark.asyncio
    async def test_generate_request(self) -> None:
        client = make_client(self.backend, APIConfig(type=APIType.VLLMGenerate, streaming=False))
        session = await make_session(client, FakeUnaryResponse(json.dumps(GENERATE_RESPONSE)))

        await session.process_request(VLLMGenerateAPIData(token_ids=GENERATE_PROMPT_IDS), stage_id=0, scheduled_time=0.0)

        assert isinstance(session.session, MagicMock)
        call = session.session.post.call_args
        assert call.args[0] == f"{BASE_URI}/inference/v1/generate"
        assert json.loads(call.kwargs["data"]) == {
            "model": MODEL,
            "token_ids": GENERATE_PROMPT_IDS,
            "sampling_params": {
                "max_tokens": client.max_completion_tokens,
                "ignore_eos": client.ignore_eos,
                "detokenize": False,
            },
            "stream": False,
        }
        metric = recorded_metric(client)
        assert metric.error is None
        assert metric.max_tokens == client.max_completion_tokens
        assert metric.ignore_eos == client.ignore_eos
        assert metric.info.request_metrics.text.input_tokens == 7
        assert metric.info.response_metrics.output_tokens == 8
        assert metric.info.response_metrics.finish_reason == "length"

    # The same 8 ids streamed in 3 chunks -> the request asks for usage on the stream; 8 output tokens with
    # one token time each over 3 content chunks, 7 prompt and 8 completion tokens from the usage chunk.
    @pytest.mark.asyncio
    async def test_generate_streaming_request(self) -> None:
        client = make_client(self.backend, APIConfig(type=APIType.VLLMGenerate, streaming=True))
        response = FakeStreamingResponse([sse_stream(generate_stream()).encode()])
        session = await make_session(client, response)

        await session.process_request(VLLMGenerateAPIData(token_ids=GENERATE_PROMPT_IDS), stage_id=0, scheduled_time=0.0)

        assert isinstance(session.session, MagicMock)
        call = session.session.post.call_args
        assert call.args[0] == f"{BASE_URI}/inference/v1/generate"
        body = json.loads(call.kwargs["data"])
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        metric = recorded_metric(client)
        assert metric.error is None
        assert isinstance(metric.info.response_metrics, StreamedResponseMetrics)
        assert metric.info.request_metrics.text.input_tokens == 7
        assert metric.info.response_metrics.output_tokens == 8
        assert metric.info.response_metrics.token_ids_returned is True
        assert len(metric.info.response_metrics.output_token_times) == 8
        assert len(metric.info.response_metrics.chunk_times) == 3
        assert metric.info.response_metrics.server_usage == GENERATE_USAGE
        assert metric.info.response_metrics.finish_reason == "length"
