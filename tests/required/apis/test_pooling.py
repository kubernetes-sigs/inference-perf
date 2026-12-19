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
"""Unit tests for vLLM's /pooling route: the request body, the vector count and size, and latency-only reporting."""

from typing import List, Mapping, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from inference_perf.apis import PoolingAPIData, PoolingResponseMetrics, RequestLifecycleMetric
from inference_perf.apis.pooling import vector_shape
from inference_perf.apis.response_errors import InBandError
from inference_perf.config import APIConfig, APIType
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


# A sequence-level response (embed) with one 384-value vector -> 1 vector of size 384, 6 prompt tokens from
# usage, no output tokens.
async def test_sequence_level_response() -> None:
    info = await PoolingAPIData(input="a b").process_response(_unary(_pooling_body([0.01] * 384)), CONFIG, _tokenizer())

    metrics = info.response_metrics
    assert isinstance(metrics, PoolingResponseMetrics)
    assert (metrics.vector_count, metrics.vector_size) == (1, 384)
    assert metrics.output_tokens == 0
    assert metrics.server_usage == USAGE
    assert info.input_tokens == 6


# A token-level response (token_embed) with six 4-value vectors for one input -> 6 vectors of size 4.
async def test_token_level_response() -> None:
    info = await PoolingAPIData(input="a b").process_response(_unary(_pooling_body(TOKEN_VECTORS)), CONFIG, _tokenizer())

    assert isinstance(info.response_metrics, PoolingResponseMetrics)
    assert (info.response_metrics.vector_count, info.response_metrics.vector_size) == (6, 4)


# A response with no usage -> the input "x y z" counted client-side as 3 tokens.
async def test_response_without_usage_counts_the_input_client_side() -> None:
    body = {"object": "list", "data": [{"index": 0, "object": "pooling", "data": [0.1, 0.9]}]}

    info = await PoolingAPIData(input="x y z").process_response(_unary(body), CONFIG, _tokenizer())

    assert info.input_tokens == 3
    assert isinstance(info.response_metrics, PoolingResponseMetrics)
    assert info.response_metrics.server_usage is None
    assert (info.response_metrics.vector_count, info.response_metrics.vector_size) == (1, 2)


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


# Vector counts and sizes over the shapes /pooling returns: vectors and token matrices, one or several
# entries, a base64 string (size unknown), lengths that differ, and bodies with no vectors.
@pytest.mark.parametrize(
    "entries, expected",
    [
        ([{"data": [0.5, 0.5, 0.5]}], (1, 3)),
        ([{"data": [0.5, 0.5, 0.5]}, {"data": [0.1, 0.2, 0.3]}], (2, 3)),
        ([{"data": [[0.5, 0.5], [0.1, 0.2], [0.3, 0.4]]}], (3, 2)),
        ([{"data": [[0.5, 0.5]]}, {"data": [[0.1, 0.2], [0.3, 0.4]]}], (3, 2)),
        ([{"data": "AACAPwAAAEA="}], (1, None)),
        ([{"data": [0.5, 0.5]}, {"data": [0.5]}], (2, None)),
        ([{"data": []}], (1, 0)),
        ([{"index": 0}], (0, None)),
        (["not an entry"], (0, None)),
        ([], (0, None)),
        (None, (0, None)),
    ],
)
def test_vector_shape(entries: object, expected: tuple[int, Optional[int]]) -> None:
    assert vector_shape(entries) == expected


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


# The per-request record of a token-level response -> vector_count 6 and vector_size 4 under response_metrics.
async def test_vector_count_and_size_are_in_the_per_request_record() -> None:
    info = await PoolingAPIData(input="a b").process_response(_unary(_pooling_body(TOKEN_VECTORS)), CONFIG, _tokenizer())

    dumped = info.model_dump()["response_metrics"]

    assert (dumped["vector_count"], dumped["vector_size"]) == (6, 4)


# A request sent for LoRA adapter "a" -> the result names adapter "a".
async def test_lora_adapter_is_recorded() -> None:
    info = await PoolingAPIData(input="a").process_response(
        _unary(_pooling_body([0.5])), CONFIG, _tokenizer(), lora_adapter="a"
    )

    assert info.lora_adapter == "a"
