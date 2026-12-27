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
"""Unit tests for vLLM's /inference/v1/generate route: the request body and the token ids read back, streamed and unary."""

import asyncio
import json
from typing import AsyncGenerator, Dict, List, Mapping, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from inference_perf.apis import RequestLifecycleMetric, StreamedResponseMetrics, UnaryResponseMetrics, VLLMGenerateAPIData
from inference_perf.apis.request_phase import watch_first_token
from inference_perf.apis.response_errors import EmptyResponseError, InBandError
from inference_perf.apis.vllm_generate import TokenIdsMissingError, generated_token_ids
from inference_perf.config import APIConfig, APIType
from inference_perf.reportgen.base import compute_request_latency_metrics, correct_streamed_response_metrics

PROMPT_IDS = [101, 102, 103, 104, 105]
OUTPUT_IDS = list(range(1000, 1064))
STREAMING = APIConfig(type=APIType.VLLMGenerate, streaming=True)
UNARY = APIConfig(type=APIType.VLLMGenerate, streaming=False)


# One choice as vLLM's GenerateTokensStreamChoice serializes it: every field present, null when unset.
def _vllm_choice(token_ids: List[int], finish_reason: Optional[str]) -> Dict[str, object]:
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


# vLLM's SSE body for OUTPUT_IDS, `per_chunk` ids per chunk, as serve_tokens_stream_generator writes it: token
# chunks with "usage": null, finish_reason "length" on the last one, then a usage chunk with no choices (10
# prompt, 64 completion, 4 cached tokens) and [DONE].
def _vllm_stream(per_chunk: int = 1, usage: bool = True) -> List[bytes]:
    frames: List[Dict[str, object]] = []
    for start in range(0, len(OUTPUT_IDS), per_chunk):
        ids = OUTPUT_IDS[start : start + per_chunk]
        last = start + per_chunk >= len(OUTPUT_IDS)
        frames.append(
            {
                "request_id": "generate-tokens-1",
                "usage": None,
                "output_mode": "tokens",
                "choices": [_vllm_choice(ids, "length" if last else None)],
            }
        )
    if usage:
        frames.append(
            {
                "request_id": "generate-tokens-1",
                "usage": {
                    "prompt_tokens": 10,
                    "total_tokens": 74,
                    "completion_tokens": 64,
                    "prompt_tokens_details": {"cached_tokens": 4},
                },
                "output_mode": "tokens",
                "choices": [],
            }
        )
    return [b"data: " + json.dumps(frame).encode() + b"\n\n" for frame in frames] + [b"data: [DONE]\n\n"]


# A streamed response whose body arrives as `chunks`.
def _streamed(chunks: List[bytes]) -> MagicMock:
    async def iter_any() -> AsyncGenerator[bytes, None]:
        for chunk in chunks:
            yield chunk

    response = MagicMock()
    response.content.iter_any = iter_any
    return response


# A unary response whose JSON body is `body`.
def _unary(body: object) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=body)
    return response


# A tokenizer that fails the test when asked to count anything: this route counts ids, not text.
def _unused_tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.count_tokens.side_effect = AssertionError("the tokenizer must not be used")
    return tokenizer


# The type is vllm_generate and the route is vLLM's /inference/v1/generate.
def test_api_type_and_route() -> None:
    data = VLLMGenerateAPIData(token_ids=PROMPT_IDS)

    assert data.get_api_type() == APIType.VLLMGenerate
    assert data.get_route() == "/inference/v1/generate"


# 5 prompt ids, the client's 16 max tokens, ignore_eos, streaming -> the ids as token_ids, max_tokens and
# ignore_eos inside sampling_params with detokenize off, the model name, and usage asked for on the stream.
async def test_streaming_request_body() -> None:
    body = await VLLMGenerateAPIData(token_ids=PROMPT_IDS).to_request_body("my-model", 16, ignore_eos=True, streaming=True)

    assert body == {
        "model": "my-model",
        "token_ids": PROMPT_IDS,
        "sampling_params": {"max_tokens": 16, "ignore_eos": True, "detokenize": False},
        "stream": True,
        "stream_options": {"include_usage": True},
    }


# A unary request with its own 7 max tokens keeps them over the client's 16 and sends no stream_options.
async def test_unary_request_body_keeps_the_requests_own_max_tokens() -> None:
    body = await VLLMGenerateAPIData(token_ids=PROMPT_IDS, max_tokens=7).to_request_body("my-model", 16, False, False)

    assert body == {
        "model": "my-model",
        "token_ids": PROMPT_IDS,
        "sampling_params": {"max_tokens": 7, "ignore_eos": False, "detokenize": False},
        "stream": False,
    }


# A body with sampling_params {max_tokens: 7, ignore_eos: true} -> 7 and True, read from inside sampling_params.
def test_requested_budget_is_read_from_sampling_params() -> None:
    data = VLLMGenerateAPIData(token_ids=PROMPT_IDS)
    payload = {"token_ids": PROMPT_IDS, "sampling_params": {"max_tokens": 7, "ignore_eos": True}}

    assert data.requested_max_tokens(payload) == 7
    assert data.requested_ignore_eos(payload) is True


# Bodies with no sampling_params, a non-object one, or one without the two keys -> None for both, and a
# top-level max_tokens or ignore_eos is not read.
@pytest.mark.parametrize(
    "payload",
    [{"max_tokens": 7, "ignore_eos": True}, {"sampling_params": [7]}, {"sampling_params": {}}],
    ids=["top level only", "not an object", "empty"],
)
def test_requested_budget_is_none_without_sampling_params(payload: Mapping[str, object]) -> None:
    data = VLLMGenerateAPIData(token_ids=PROMPT_IDS)

    assert data.requested_max_tokens(payload) is None
    assert data.requested_ignore_eos(payload) is None


# sampling_params {max_tokens: true, ignore_eos: 1} and {max_tokens: "7", ignore_eos: "true"} -> None for both: a
# bool or a string is not a budget, and 1 or "true" is not a bool.
@pytest.mark.parametrize("max_tokens, ignore_eos", [(True, 1), ("7", "true")], ids=["bool and int", "strings"])
def test_requested_budget_rejects_the_wrong_types(max_tokens: object, ignore_eos: object) -> None:
    data = VLLMGenerateAPIData(token_ids=PROMPT_IDS)
    payload = {"sampling_params": {"max_tokens": max_tokens, "ignore_eos": ignore_eos}}

    assert data.requested_max_tokens(payload) is None
    assert data.requested_ignore_eos(payload) is None


# Bodies whose choices carry [1, 2] and [3] -> [1, 2, 3]; choices that is not a list, a choice that is not an
# object and a choice without a token_ids list add nothing.
def test_generated_token_ids_reads_every_choice() -> None:
    assert generated_token_ids({"choices": [{"token_ids": [1, 2]}, {"token_ids": [3]}]}) == [1, 2, 3]
    assert generated_token_ids({"choices": "x"}) == []
    assert generated_token_ids({}) == []
    assert generated_token_ids({"choices": ["x", {"index": 0}, {"token_ids": None}, {"token_ids": [7]}]}) == [7]


# 64 ids, one per chunk, in vLLM's format, for LoRA adapter "adapter-a" -> 64 output tokens with a token time
# each, the ids kept in order, finish_reason "length", the usage chunk as server_usage with its 10 prompt tokens
# as input tokens (not the 5 ids sent), the adapter and the raw stream on the result. The tokenizer is never called.
async def test_stream_counts_one_token_per_returned_id() -> None:
    data = VLLMGenerateAPIData(token_ids=PROMPT_IDS)

    info = await data.process_response(_streamed(_vllm_stream()), STREAMING, _unused_tokenizer(), lora_adapter="adapter-a")

    assert info.lora_adapter == "adapter-a"
    assert info.extra_info["raw_response"].endswith("data: [DONE]\n\n")
    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert data.model_response_ids == OUTPUT_IDS
    assert info.response_metrics.output_tokens == 64
    assert info.response_metrics.token_ids_returned is True
    assert len(info.response_metrics.chunk_times) == 64
    assert info.response_metrics.output_token_times == info.response_metrics.chunk_times
    assert info.response_metrics.finish_reason == "length"
    assert info.request_metrics.text is not None and info.request_metrics.text.input_tokens == 10
    assert info.response_metrics.server_usage == {
        "prompt_tokens": 10,
        "total_tokens": 74,
        "completion_tokens": 64,
        "prompt_tokens_details": {"cached_tokens": 4},
    }


# 64 ids, 4 per chunk -> 16 content chunks and 64 token times, 4 at each chunk's arrival time.
async def test_multi_id_chunks_give_one_token_time_per_id() -> None:
    data = VLLMGenerateAPIData(token_ids=PROMPT_IDS)

    info = await data.process_response(_streamed(_vllm_stream(per_chunk=4)), STREAMING, _unused_tokenizer())

    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert data.model_response_ids == OUTPUT_IDS
    assert info.response_metrics.output_tokens == 64
    assert len(info.response_metrics.chunk_times) == 16
    assert info.response_metrics.output_token_times == [t for t in info.response_metrics.chunk_times for _ in range(4)]


# The same stream without its usage chunk -> the 5 ids sent as input tokens, 64 output tokens from the ids,
# no server usage.
async def test_stream_without_usage_counts_the_ids_on_both_sides() -> None:
    info = await VLLMGenerateAPIData(token_ids=PROMPT_IDS).process_response(
        _streamed(_vllm_stream(usage=False)), STREAMING, _unused_tokenizer()
    )

    assert info.request_metrics.text is not None and info.request_metrics.text.input_tokens == 5
    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert info.response_metrics.output_tokens == 64
    assert info.response_metrics.server_usage is None


# 64 ids through the report's token timeline -> the 64 token times kept as they are (the tokenizer is never
# called), no client/server count mismatch, a TTFT and a time to first output token equal to it. The stored
# chunks are the raw ones, one per chunk time.
async def test_stream_feeds_the_reports_token_timeline() -> None:
    info = await VLLMGenerateAPIData(token_ids=PROMPT_IDS).process_response(
        _streamed(_vllm_stream()), STREAMING, _unused_tokenizer()
    )
    metric = RequestLifecycleMetric(scheduled_time=0.0, start_time=0.0, end_time=9.0, request_data="", info=info, error=None)

    mismatch = correct_streamed_response_metrics(metric, _unused_tokenizer())

    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert mismatch is False
    assert len(info.response_metrics.output_token_times) == 64
    assert len(info.response_metrics.response_chunks) == len(info.response_metrics.chunk_times) == 64
    assert json.loads(info.response_metrics.response_chunks[0])["choices"][0]["token_ids"] == [1000]
    latency = compute_request_latency_metrics(metric)
    assert latency["time_to_first_token"] is not None
    assert latency["time_to_first_output_token"] == latency["time_to_first_token"]


# Two ids, then a chunk with finish_reason "stop" and an empty token_ids list -> 2 output tokens over 2 content
# chunks: the closing chunk adds no token, and its finish_reason is kept.
async def test_closing_chunk_without_ids_is_not_a_token() -> None:
    chunks = [
        b'data: {"choices": [{"index": 0, "finish_reason": null, "token_ids": [7]}]}\n\n',
        b'data: {"choices": [{"index": 0, "finish_reason": null, "token_ids": [8]}]}\n\n',
        b'data: {"choices": [{"index": 0, "finish_reason": "stop", "token_ids": []}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    data = VLLMGenerateAPIData(token_ids=PROMPT_IDS)

    info = await data.process_response(_streamed(chunks), STREAMING, _unused_tokenizer())

    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert data.model_response_ids == [7, 8]
    assert info.response_metrics.output_tokens == 2
    assert len(info.response_metrics.chunk_times) == 2
    assert info.response_metrics.finish_reason == "stop"


# Three id chunks read in a task that watches for the first token -> reported once, on the first id chunk. The
# parser reports the first chunk that carries ids, though no chunk of this route has text.
async def test_first_token_is_reported_on_the_first_id_chunk() -> None:
    seen = 0

    async def send() -> None:
        def first_token() -> None:
            nonlocal seen
            seen += 1

        watch_first_token(first_token)
        chunks = [b'data: {"choices": [{"index": 0, "token_ids": [%d]}]}\n\n' % i for i in (7, 8, 9)]
        await VLLMGenerateAPIData(token_ids=PROMPT_IDS).process_response(
            _streamed([*chunks, b"data: [DONE]\n\n"]), STREAMING, _unused_tokenizer()
        )

    await asyncio.create_task(send())

    assert seen == 1


# A stream of only [DONE] carries no ids and no usage -> EmptyResponseError, not a zero-token success.
async def test_empty_stream_is_an_error() -> None:
    with pytest.raises(EmptyResponseError):
        await VLLMGenerateAPIData(token_ids=PROMPT_IDS).process_response(
            _streamed([b"data: [DONE]\n\n"]), STREAMING, _unused_tokenizer()
        )


# A stream with no ids but a usage chunk that says 0 completion tokens and names no prompt count -> a
# zero-token success, with the 5 ids sent as input tokens.
async def test_stream_with_usage_but_no_ids_is_not_an_error() -> None:
    chunks = [b'data: {"choices": [], "usage": {"completion_tokens": 0}}\n\n', b"data: [DONE]\n\n"]

    info = await VLLMGenerateAPIData(token_ids=PROMPT_IDS).process_response(_streamed(chunks), STREAMING, _unused_tokenizer())

    assert info.request_metrics.text is not None and info.request_metrics.text.input_tokens == 5
    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert info.response_metrics.output_tokens == 0
    assert info.response_metrics.token_ids_returned is False


# A text-only stream, no ids, whose usage counts 2 completion tokens -> TokenIdsMissingError that keeps the raw
# stream, not a zero-token success.
async def test_stream_with_completion_tokens_but_no_ids_is_an_error() -> None:
    chunks = [
        b'data: {"choices": [{"index": 0, "text": "Hi"}]}\n\n',
        b'data: {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}\n\n',
        b"data: [DONE]\n\n",
    ]

    with pytest.raises(TokenIdsMissingError, match="2 completion tokens") as raised:
        await VLLMGenerateAPIData(token_ids=PROMPT_IDS).process_response(_streamed(chunks), STREAMING, _unused_tokenizer())

    assert '"text": "Hi"' in raised.value.raw_content


# The error frame vLLM streams when generation fails mid-request -> InBandError.
async def test_stream_error_frame_is_an_error() -> None:
    error = {"error": {"message": "boom", "type": "InternalServerError", "param": None, "code": 500}}
    chunks = [b"data: " + json.dumps(error).encode() + b"\n\n", b"data: [DONE]\n\n"]

    with pytest.raises(InBandError):
        await VLLMGenerateAPIData(token_ids=PROMPT_IDS).process_response(_streamed(chunks), STREAMING, _unused_tokenizer())


# vLLM's unary body for LoRA adapter "adapter-a": 3 ids, finish_reason "length", usage 7 prompt / 3
# completion -> 3 output tokens, the ids kept, 7 input tokens from usage, the adapter on the result, and the
# tokenizer never called.
async def test_unary_response() -> None:
    usage = {"prompt_tokens": 7, "total_tokens": 10, "completion_tokens": 3, "completion_tokens_details": None}
    body = {
        "request_id": "generate-tokens-1",
        "model": "my-model",
        "created": 1750000000,
        "usage": usage,
        "prompt_token_ids": None,
        "output_mode": "tokens",
        "choices": [_vllm_choice([11, 12, 13], "length")],
    }
    data = VLLMGenerateAPIData(token_ids=PROMPT_IDS)

    info = await data.process_response(_unary(body), UNARY, _unused_tokenizer(), lora_adapter="adapter-a")

    assert info.lora_adapter == "adapter-a"
    assert data.model_response_ids == [11, 12, 13]
    assert info.request_metrics.text is not None and info.request_metrics.text.input_tokens == 7
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 3
    assert info.response_metrics.server_usage == usage
    assert info.response_metrics.finish_reason == "length"


# A unary body with 2 ids and no usage, as llm-d-inference-sim returns it -> the 5 ids sent as input tokens,
# 2 output tokens, no server usage.
async def test_unary_response_without_usage() -> None:
    body = {
        "model": "my-model",
        "choices": [{"index": 0, "finish_reason": "stop", "token_ids": [11, 12]}],
        "request_id": "1",
        "ec_transfer_params": None,
    }

    info = await VLLMGenerateAPIData(token_ids=PROMPT_IDS).process_response(_unary(body), UNARY, _unused_tokenizer())

    assert info.request_metrics.text is not None and info.request_metrics.text.input_tokens == 5
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 2
    assert info.response_metrics.server_usage is None
    assert info.response_metrics.finish_reason == "stop"


# A unary body with no ids but a usage object (5 prompt, 0 completion tokens) -> a zero-token success.
async def test_unary_response_with_usage_but_no_ids() -> None:
    body = {"choices": [{"index": 0, "finish_reason": "length", "token_ids": []}], "usage": {"prompt_tokens": 5}}

    info = await VLLMGenerateAPIData(token_ids=PROMPT_IDS).process_response(_unary(body), UNARY, _unused_tokenizer())

    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 0


# A text-only unary body, no ids, whose usage counts 2 completion tokens -> TokenIdsMissingError.
async def test_unary_response_with_completion_tokens_but_no_ids_is_an_error() -> None:
    body = {"choices": [{"index": 0, "text": "Hi"}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}

    with pytest.raises(TokenIdsMissingError, match="2 completion tokens"):
        await VLLMGenerateAPIData(token_ids=PROMPT_IDS).process_response(_unary(body), UNARY, _unused_tokenizer())


# Text-only unary bodies, no ids, whose usage gives completion_tokens as true, "2" or 2.0 -> a zero-token success, not
# TokenIdsMissingError: only an int that is not a bool is a count of tokens that came back without ids.
@pytest.mark.parametrize("completion_tokens", [True, "2", 2.0], ids=["bool", "string", "float"])
async def test_unary_completion_tokens_that_are_not_an_int_are_not_a_count(completion_tokens: object) -> None:
    body = {"choices": [{"index": 0, "text": "Hi"}], "usage": {"prompt_tokens": 5, "completion_tokens": completion_tokens}}

    info = await VLLMGenerateAPIData(token_ids=PROMPT_IDS).process_response(_unary(body), UNARY, _unused_tokenizer())

    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 0


# A unary body whose usage says prompt_tokens: true -> the 5 ids sent as input tokens: a bool is not a count.
async def test_bool_prompt_tokens_fall_back_to_the_ids_sent() -> None:
    body = {"choices": [_vllm_choice([11, 12], "length")], "usage": {"prompt_tokens": True, "completion_tokens": 2}}

    info = await VLLMGenerateAPIData(token_ids=PROMPT_IDS).process_response(_unary(body), UNARY, _unused_tokenizer())

    assert info.request_metrics.text is not None and info.request_metrics.text.input_tokens == 5


# Unary bodies with neither ids nor usage ({}, a null token_ids, a usage that is not an object) and a body that
# is not an object -> EmptyResponseError.
@pytest.mark.parametrize(
    "body",
    [{}, {"choices": [{"index": 0, "token_ids": None}]}, {"choices": [], "usage": 3}, [1, 2]],
    ids=["empty", "null ids", "usage not an object", "not an object"],
)
async def test_unary_response_without_ids_or_usage_is_an_error(body: object) -> None:
    with pytest.raises(EmptyResponseError):
        await VLLMGenerateAPIData(token_ids=PROMPT_IDS).process_response(_unary(body), UNARY, _unused_tokenizer())


# A 200 whose unary body is vLLM's error object -> InBandError, not a zero-token success.
async def test_unary_error_body_is_an_error() -> None:
    body = {"error": {"message": "boom", "type": "BadRequestError", "param": None, "code": 400}}

    with pytest.raises(InBandError):
        await VLLMGenerateAPIData(token_ids=PROMPT_IDS).process_response(_unary(body), UNARY, _unused_tokenizer())
