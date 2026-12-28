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
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from inference_perf.apis import EmbeddingsAPIData, RequestLifecycleMetric, UnaryResponseMetrics
from inference_perf.apis.response_errors import InBandError
from inference_perf.config import APIConfig, APIType, EmbeddingsConfig, EmbeddingsEncodingFormat
from inference_perf.reportgen.base import compute_request_latency_metrics


def _make_tokenizer() -> MagicMock:
    tok = MagicMock()
    tok.count_tokens = lambda text, **kw: max(1, len((text or "").split()))
    return tok


def _make_response(body: object) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=body)
    return response


_CONFIG = APIConfig(type=APIType.Embeddings)


def test_embeddings_api_type_and_route() -> None:
    data = EmbeddingsAPIData(input="hello")
    assert data.get_api_type() == APIType.Embeddings
    assert data.get_route() == "/v1/embeddings"


def test_embeddings_from_texts_applies_options() -> None:
    options = EmbeddingsConfig(batch_size=2, dimensions=128, encoding_format=EmbeddingsEncodingFormat.FLOAT)
    batch = EmbeddingsAPIData.from_texts(["a", "b"], options)
    assert batch.input == ["a", "b"]
    assert batch.dimensions == 128
    assert batch.encoding_format == EmbeddingsEncodingFormat.FLOAT

    # One text is sent as a plain string; no options means server defaults.
    single = EmbeddingsAPIData.from_texts(["a"], None)
    assert single.input == "a"
    assert single.dimensions is None
    assert single.encoding_format is None


def test_embeddings_from_texts_rejects_empty_batch() -> None:
    with pytest.raises(ValueError, match="at least one input"):
        EmbeddingsAPIData.from_texts([], None)


@pytest.mark.asyncio
async def test_embeddings_request_body_single_string() -> None:
    data = EmbeddingsAPIData(input="Hello, world!")
    # Generation-only arguments (max_tokens, ignore_eos, streaming) are not sent,
    # and unset optional fields are left out so the server uses its defaults.
    assert await data.to_request_body("test-model", 100, True, False) == {
        "model": "test-model",
        "input": "Hello, world!",
    }


@pytest.mark.asyncio
async def test_embeddings_request_body_batch_with_options() -> None:
    data = EmbeddingsAPIData(
        input=["first text", "second text"],
        dimensions=256,
        encoding_format=EmbeddingsEncodingFormat.BASE64,
    )
    assert await data.to_request_body("test-model", 100, False, False) == {
        "model": "test-model",
        "input": ["first text", "second text"],
        "dimensions": 256,
        "encoding_format": "base64",
    }


@pytest.mark.asyncio
async def test_embeddings_process_response_uses_server_prompt_tokens() -> None:
    data = EmbeddingsAPIData(input=["one two", "three"])
    response = _make_response(
        {
            "object": "list",
            "data": [
                {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]},
                {"object": "embedding", "index": 1, "embedding": [0.4, 0.5, 0.6]},
            ],
            "usage": {"prompt_tokens": 9, "total_tokens": 9},
        }
    )

    info = await data.process_response(response, _CONFIG, _make_tokenizer())

    assert info.request_metrics.text.input_tokens == 9
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 0
    assert info.response_metrics.server_usage == {"prompt_tokens": 9, "total_tokens": 9}
    # The vectors are not kept anywhere on the result.
    assert info.extra_info == {}


@pytest.mark.asyncio
async def test_embeddings_process_response_falls_back_without_server_usage() -> None:
    # Without usage.prompt_tokens, every input in the batch is tokenized client-side.
    data = EmbeddingsAPIData(input=["one two", "three four five"])
    response = _make_response({"data": [{"index": 0, "embedding": [0.1]}, {"index": 1, "embedding": [0.2]}]})

    info = await data.process_response(response, _CONFIG, _make_tokenizer())

    assert info.request_metrics.text.input_tokens == 5
    assert info.response_metrics is not None
    assert info.response_metrics.server_usage is None


# A 200 whose JSON body is {"error": {"message": "model is overloaded", ...}}
# must raise InBandError carrying that body's JSON, not return a zero-token success.
@pytest.mark.asyncio
async def test_embeddings_process_response_raises_on_in_band_error() -> None:
    body = {"error": {"message": "model is overloaded", "type": "server_error", "code": 503}}
    with pytest.raises(InBandError) as raised:
        await EmbeddingsAPIData(input="hello").process_response(_make_response(body), _CONFIG, _make_tokenizer())
    assert json.loads(str(raised.value)) == body


@pytest.mark.asyncio
async def test_embeddings_leave_token_latency_metrics_unset() -> None:
    # An embeddings response has no generated tokens, so TTFT, TPOT and ITL do
    # not apply: they must be None, not 0.
    data = EmbeddingsAPIData(input="hello world")
    info = await data.process_response(
        _make_response({"data": [{"index": 0, "embedding": [0.1]}], "usage": {"prompt_tokens": 2}}),
        _CONFIG,
        _make_tokenizer(),
    )
    metric = RequestLifecycleMetric(scheduled_time=0.0, start_time=1.0, end_time=1.5, request_data="{}", info=info, error=None)

    latency = compute_request_latency_metrics(metric)

    assert latency["request_latency"] == 0.5
    assert latency["time_to_first_token"] is None
    assert latency["time_per_output_token"] is None
    assert latency["inter_token_latency"] is None
    assert latency["inter_token_latency_deltas"] == []


# A 200 whose body carries no embeddings: no "data", usage alone, an empty list, "data" that is not a list, an
# entry that is not an object, an entry without an embedding, usage that is not an object, a body that is not an object.
# Each raises ValidationError, so the client records a failed request instead of a success with input tokens.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"usage": {"prompt_tokens": 9}},
        {"data": [], "usage": {"prompt_tokens": 9}},
        {"data": {"index": 0, "embedding": [0.1]}},
        {"data": [1]},
        {"data": [{"index": 0}]},
        {"data": [{"index": 0, "embedding": [0.1]}], "usage": 3},
        [1, 2],
    ],
    ids=[
        "empty object",
        "usage only",
        "empty list",
        "data not a list",
        "entry not an object",
        "entry without an embedding",
        "usage not an object",
        "not an object",
    ],
)
async def test_embeddings_process_response_raises_on_body_without_embeddings(body: object) -> None:
    with pytest.raises(ValidationError):
        await EmbeddingsAPIData(input=["a", "b"]).process_response(_make_response(body), _CONFIG, _make_tokenizer())


# The API returns one entry per input, so fewer or more entries than texts sent is a failed request.
@pytest.mark.asyncio
@pytest.mark.parametrize(("texts", "entries"), [(["a", "b"], 1), (["a", "b"], 3), ("a", 2)])
async def test_embeddings_process_response_raises_on_entry_count_mismatch(texts: str | list[str], entries: int) -> None:
    body = {"data": [{"index": i, "embedding": [0.1]} for i in range(entries)], "usage": {"prompt_tokens": 9}}
    with pytest.raises(ValueError, match=f"{entries} entries"):
        await EmbeddingsAPIData(input=texts).process_response(_make_response(body), _CONFIG, _make_tokenizer())


# encoding_format: base64 returns each vector as a string, and usage is optional: both are valid bodies.
@pytest.mark.asyncio
async def test_embeddings_process_response_accepts_float_and_base64_vectors() -> None:
    info = await EmbeddingsAPIData(input=["a", "b"]).process_response(
        _make_response({"data": [{"index": 0, "embedding": [0.1]}, {"index": 1, "embedding": "AACAPw=="}]}),
        _CONFIG,
        _make_tokenizer(),
    )
    assert info.request_metrics.text.input_tokens == 2
