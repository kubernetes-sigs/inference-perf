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
"""Unit tests for vLLM's /pooling route: the request body, the output record of each encoding, and latency-only reporting."""

import base64
import struct
from typing import List, Mapping, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from inference_perf.apis import PoolingAPIData, PoolingResponseMetrics, RequestLifecycleMetric
from inference_perf.apis.response_errors import InBandError
from inference_perf.config import APIConfig, APIType, PoolingConfig, PoolingEmbedDType, PoolingEncodingFormat
from inference_perf.reportgen.base import compute_request_latency_metrics

CONFIG = APIConfig(type=APIType.Pooling)
USAGE = {"prompt_tokens": 6, "total_tokens": 6, "completion_tokens": 0, "completion_tokens_details": None}


# vLLM's /pooling body for one input whose pooled output is `output`, as PoolingResponse serializes it
# (vllm/entrypoints/pooling/pooling/protocol.py at vllm-project/vllm acc96673): a list of
# {index, object: "pooling", data} entries and a usage object with no completion tokens.
def _pooling_body(*outputs: object) -> Mapping[str, object]:
    return {
        "id": "pool-8f2c4b1e9a7d4c3b",
        "object": "list",
        "created": 1765200000,
        "model": "intfloat/e5-small-v2",
        "data": [{"index": i, "object": "pooling", "data": output} for i, output in enumerate(outputs)],
        "usage": USAGE,
    }


# A unary response whose JSON body is `body`.
def _unary(body: Mapping[str, object]) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=body)
    return response


# Counts whitespace-separated words, so "a b c" -> 3.
def _tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.count_tokens = lambda text, **kwargs: len(text.split())
    return tokenizer


# Six token vectors of 4 values each, as a token-level task (token_embed) returns them for a 6-token input.
TOKEN_VECTORS: List[List[float]] = [[0.25 * t, -0.5, 0.125, 1.0] for t in range(6)]


# The type is pooling and the route is vLLM's /pooling.
def test_api_type_and_route() -> None:
    data = PoolingAPIData(input="hi")

    assert data.get_api_type() == APIType.Pooling
    assert data.get_route() == "/pooling"


# Input "hello world" with the client's 16 max tokens, ignore_eos and streaming -> only model and input:
# nothing generates, and with no task the server runs the model's own pooling task.
async def test_request_body_is_model_and_input() -> None:
    body = await PoolingAPIData(input="hello world").to_request_body("my-model", 16, ignore_eos=True, streaming=True)

    assert body == {"model": "my-model", "input": "hello world"}


# api.pooling with encoding_format base64 and embed_dtype float16 -> both in the body.
async def test_request_body_carries_the_configured_encoding() -> None:
    options = PoolingConfig(encoding_format=PoolingEncodingFormat.BASE64, embed_dtype=PoolingEmbedDType.FLOAT16)
    data = PoolingAPIData.from_text("hello world", options)

    body = await data.to_request_body("my-model", 16, ignore_eos=True, streaming=False)

    assert body == {"model": "my-model", "input": "hello world", "encoding_format": "base64", "embed_dtype": "float16"}


# A sequence-level response (embed) with one 384-value vector -> 1 vector of size 384, 6 prompt tokens from
# usage, no output tokens.
async def test_sequence_level_response() -> None:
    info = await PoolingAPIData(input="a b").process_response(_unary(_pooling_body([0.01] * 384)), CONFIG, _tokenizer())

    metrics = info.response_metrics
    assert isinstance(metrics, PoolingResponseMetrics)
    assert (metrics.outputs, metrics.shapes, metrics.elements, metrics.bytes) == (1, [[384]], 384, None)
    assert (metrics.encoding, metrics.embed_dtype) == (None, None)
    assert metrics.output_tokens == 0
    assert metrics.server_usage == USAGE
    assert info.input_tokens == 6


# A token-level response (token_embed) with six 4-value vectors for one input -> 1 output of shape [6, 4], 24 values.
async def test_token_level_response() -> None:
    info = await PoolingAPIData(input="a b").process_response(_unary(_pooling_body(TOKEN_VECTORS)), CONFIG, _tokenizer())

    assert isinstance(info.response_metrics, PoolingResponseMetrics)
    assert (info.response_metrics.outputs, info.response_metrics.shapes, info.response_metrics.elements) == (1, [[6, 4]], 24)


# base64 'AACAPwAAAEA=' (float32 1.0 and 2.0, as encode_pooling_output_base64 writes them) -> 8 bytes and 2 values
# with the server's default dtype or float32, 4 values in a 2-byte dtype and 8 in a 1-byte one.
@pytest.mark.parametrize(
    "embed_dtype, elements",
    [(None, 2), *zip(PoolingEmbedDType, (2, 4, 4, 8, 8), strict=True)],
)
async def test_base64_elements_follow_the_requested_dtype(embed_dtype: Optional[PoolingEmbedDType], elements: int) -> None:
    assert base64.b64encode(struct.pack("<2f", 1.0, 2.0)) == b"AACAPwAAAEA="
    data = PoolingAPIData(input="a b", encoding_format=PoolingEncodingFormat.BASE64, embed_dtype=embed_dtype)

    info = await data.process_response(_unary(_pooling_body("AACAPwAAAEA=")), CONFIG, _tokenizer())

    metrics = info.response_metrics
    assert isinstance(metrics, PoolingResponseMetrics)
    assert (metrics.encoding, metrics.embed_dtype) == ("base64", embed_dtype and embed_dtype.value)
    assert (metrics.bytes, metrics.elements) == (8, elements)


# A response with no usage -> the input "x y z" counted client-side as 3 tokens.
async def test_response_without_usage_counts_the_input_client_side() -> None:
    body = {"object": "list", "data": [{"index": 0, "object": "pooling", "data": [0.1, 0.9]}]}

    info = await PoolingAPIData(input="x y z").process_response(_unary(body), CONFIG, _tokenizer())

    assert info.input_tokens == 3
    assert isinstance(info.response_metrics, PoolingResponseMetrics)
    assert info.response_metrics.server_usage is None
    assert (info.response_metrics.outputs, info.response_metrics.shapes) == (1, [[2]])


# usage.prompt_tokens of true is not a count -> the input "x y z" counted client-side as 3 tokens, not 1.
async def test_boolean_prompt_tokens_count_the_input_client_side() -> None:
    body = {**_pooling_body([0.1, 0.9]), "usage": {**USAGE, "prompt_tokens": True}}

    info = await PoolingAPIData(input="x y z").process_response(_unary(body), CONFIG, _tokenizer())

    assert info.input_tokens == 3


# A 200 whose body is vLLM's error object -> InBandError.
async def test_error_payload_is_an_error() -> None:
    body = {"error": {"message": "Unsupported task: 'classify'", "type": "BadRequestError", "code": 400}}

    with pytest.raises(InBandError):
        await PoolingAPIData(input="a").process_response(_unary(body), CONFIG, _tokenizer())


# Outputs, shapes, elements and bytes over the bodies /pooling returns: float outputs of rank 1, 2 and 3 (the rank
# vector_count and vector_size could not describe), several entries, lengths that differ, base64 strings with no,
# one and two padding characters, and entries that state neither a shape nor a size.
@pytest.mark.parametrize(
    "entries, expected",
    [
        ([{"data": [0.5, 0.5, 0.5]}], (1, [[3]], 3, None)),
        ([{"data": [[0.5, 0.5], [0.1, 0.2], [0.3, 0.4]]}], (1, [[3, 2]], 6, None)),
        ([{"data": [[[0.5] * 4] * 3] * 2}], (1, [[2, 3, 4]], 24, None)),
        ([{"data": [0.5, 0.5]}, {"data": [0.5]}], (2, [[2], [1]], 3, None)),
        ([{"data": []}], (1, [[0]], 0, None)),
        ([{"data": "AACAPwAAAEAAAEBA"}], (1, None, 3, 12)),
        ([{"data": "AACAPwAAAEA="}, {"data": "AACAPw=="}], (2, None, 3, 12)),
        ([{"data": "AACAPw=="}, {"data": [0.5]}], (2, None, None, None)),
        ([{"data": 0.5}], (1, None, None, None)),
        ([{"index": 0}], (0, None, None, None)),
        (["not an entry"], (0, None, None, None)),
        ([], (0, None, None, None)),
        (None, (0, None, None, None)),
    ],
)
async def test_output_record(entries: object, expected: tuple[int, object, Optional[int], Optional[int]]) -> None:
    info = await PoolingAPIData(input="a").process_response(_unary({"data": entries}), CONFIG, _tokenizer())

    metrics = info.response_metrics
    assert isinstance(metrics, PoolingResponseMetrics)
    assert (metrics.outputs, metrics.shapes, metrics.elements, metrics.bytes) == expected


# A pooling request that took 0.4 s -> request latency 0.4 s; TTFT, TPOT, ITL and NTPOT unset, also with the
# server's output count (0) selected.
@pytest.mark.parametrize("use_server_output_tokens", [False, True])
async def test_reports_request_latency_only(use_server_output_tokens: bool) -> None:
    info = await PoolingAPIData(input="a b").process_response(_unary(_pooling_body(TOKEN_VECTORS)), CONFIG, _tokenizer())
    metric = RequestLifecycleMetric(
        request_data="{}", info=info, error=None, start_time=10.0, end_time=10.4, scheduled_time=10.0
    )

    latency = compute_request_latency_metrics(metric, use_server_output_tokens)

    assert latency["request_latency"] == pytest.approx(0.4)
    for key in ("time_to_first_token", "time_per_output_token", "inter_token_latency", "normalized_time_per_output_token"):
        assert latency[key] is None


# The per-request record of a token-level response -> 1 output of shape [6, 4] under response_metrics.
async def test_output_record_is_in_the_per_request_record() -> None:
    info = await PoolingAPIData(input="a b").process_response(_unary(_pooling_body(TOKEN_VECTORS)), CONFIG, _tokenizer())

    dumped = info.model_dump()["response_metrics"]

    assert (dumped["outputs"], dumped["shapes"]) == (1, [[6, 4]])


# A request sent for LoRA adapter "a" -> the result names adapter "a".
async def test_lora_adapter_is_recorded() -> None:
    info = await PoolingAPIData(input="a").process_response(
        _unary(_pooling_body([0.5])), CONFIG, _tokenizer(), lora_adapter="a"
    )

    assert info.lora_adapter == "a"
