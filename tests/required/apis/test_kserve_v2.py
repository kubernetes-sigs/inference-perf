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
"""Unit tests for KServe v2 HTTP inference and Triton generate endpoints (#967)."""

import json
from typing import AsyncGenerator, List, Mapping
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from inference_perf.apis import (
    KServeV2GenerateAPIData,
    KServeV2InferAPIData,
    LazyLoadInferenceAPIData,
    RequestLifecycleMetric,
    StreamedResponseMetrics,
    UnaryResponseMetrics,
)
from inference_perf.apis.kserve_v2 import build_kserve_v2_route, extract_generate_stream_text
from inference_perf.apis.response_errors import EmptyResponseError, InBandError, InvalidResponseError
from inference_perf.config import (
    APIConfig,
    APIType,
    Config,
    DataConfig,
    DataGenType,
    Distribution,
    DistributionType,
    KServeV2DataType,
    KServeV2GenerateConfig,
    KServeV2InferConfig,
    LoadConfig,
    LoadType,
    MetricsClientConfig,
    MetricsClientType,
    ModelServerClientConfig,
    ModelServerType,
    MultiLoRAConfig,
    ResponseFormat,
)
from inference_perf.datagen.synthetic.mock_datagen import MockDataGenerator
from inference_perf.datagen.synthetic.synthetic_datagen import SyntheticDataGenerator
from inference_perf.reportgen.base import _chunk_content, correct_streamed_response_metrics


def _streamed(chunks: List[bytes]) -> MagicMock:
    async def iter_any() -> AsyncGenerator[bytes, None]:
        for chunk in chunks:
            yield chunk

    response = MagicMock()
    response.content.iter_any = iter_any
    return response


def _unary(body: Mapping[str, object]) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=body)
    response.headers = {}
    return response


def _tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.count_tokens = lambda text, **kwargs: len(text.split())
    inner = MagicMock()
    inner.encode = lambda text, **kwargs: [100 + i for i, _ in enumerate(text.split())]
    inner.decode = lambda ids, **kwargs: " ".join(f"tok{i}" for i in ids)
    inner.vocab_size = 50000
    tokenizer.get_tokenizer.return_value = inner
    return tokenizer


def test_build_kserve_v2_route_encodes_model_and_version() -> None:
    assert build_kserve_v2_route("llama3", "infer") == "/v2/models/llama3/infer"
    assert build_kserve_v2_route("org/model", "infer") == "/v2/models/org%2Fmodel/infer"
    assert build_kserve_v2_route("llama3", "generate_stream", "2") == "/v2/models/llama3/versions/2/generate_stream"


async def test_kserve_v2_infer_bytes_request_and_response() -> None:
    opts = KServeV2InferConfig(
        input_name="prompt_in",
        input_datatype=KServeV2DataType.BYTES,
        output_name="text_out",
        output_datatype=KServeV2DataType.BYTES,
        model_version="1",
        max_tokens_input_name="max_tokens",
        parameters={"temperature": 0.0, "ignore_eos": True},
    )
    data = KServeV2InferAPIData.from_prompt("hello world", max_tokens=16, options=opts)
    assert data.get_api_type() == APIType.KServeV2Infer

    body = await data.to_request_body("my-model", max_tokens=32, ignore_eos=True, streaming=False)
    assert data.get_route() == "/v2/models/my-model/versions/1/infer"
    assert body == {
        "inputs": [
            {"name": "prompt_in", "shape": [1], "datatype": "BYTES", "data": ["hello world"]},
            {"name": "max_tokens", "shape": [1], "datatype": "INT32", "data": [16]},
        ],
        "outputs": [{"name": "text_out"}],
        "parameters": {"temperature": 0.0, "ignore_eos": True},
    }
    assert data.requested_max_tokens(body) == 16
    assert data.requested_ignore_eos(body) is True

    resp = _unary(
        {
            "model_name": "my-model",
            "model_version": "1",
            "outputs": [
                {"name": "other", "datatype": "FP32", "shape": [1], "data": [0.5]},
                {"name": "text_out", "datatype": "BYTES", "shape": [1], "data": ["one two three"]},
            ],
        }
    )
    info = await data.process_response(resp, APIConfig(type=APIType.KServeV2Infer), _tokenizer())
    assert info.request_metrics.text.input_tokens == 2
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 3
    assert data.model_response == "one two three"


async def test_kserve_v2_infer_token_ids_and_numeric_output() -> None:
    opts = KServeV2InferConfig(
        input_name="input_ids",
        input_datatype=KServeV2DataType.INT64,
        output_datatype=KServeV2DataType.FP32,
    )
    data = KServeV2InferAPIData.from_prompt("a b c", options=opts, prompt_token_ids=[10, 20, 30])
    body = await data.to_request_body("embed-model", max_tokens=0, ignore_eos=False, streaming=False)
    assert data.get_route() == "/v2/models/embed-model/infer"
    assert body == {"inputs": [{"name": "input_ids", "shape": [1, 3], "datatype": "INT64", "data": [10, 20, 30]}]}
    assert data.requested_max_tokens(body) is None
    assert data.requested_ignore_eos(body) is None

    resp = _unary({"outputs": [{"name": "embeddings", "datatype": "FP32", "shape": [1, 2], "data": [0.1, 0.2]}]})
    info = await data.process_response(resp, APIConfig(type=APIType.KServeV2Infer), _tokenizer())
    assert info.request_metrics.text.input_tokens == 3
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 0


async def test_kserve_v2_infer_missing_token_ids_raises() -> None:
    opts = KServeV2InferConfig(input_name="input_ids", input_datatype=KServeV2DataType.INT32)
    data = KServeV2InferAPIData.from_prompt("a b", options=opts)
    with pytest.raises(ValueError, match="prompt_token_ids"):
        await data.to_request_body("m", max_tokens=8, ignore_eos=False, streaming=False)


async def test_kserve_v2_infer_error_and_validation_failures() -> None:
    cfg = APIConfig(type=APIType.KServeV2Infer)
    tok = _tokenizer()

    data = KServeV2InferAPIData.from_prompt("hi")
    with pytest.raises(InBandError):
        await data.process_response(_unary({"error": "model not found"}), cfg, tok)

    with pytest.raises(EmptyResponseError):
        await data.process_response(_unary({"outputs": []}), cfg, tok)

    named = KServeV2InferAPIData.from_prompt("hi", options=KServeV2InferConfig(output_name="wanted"))
    with pytest.raises(InvalidResponseError, match="wanted"):
        await named.process_response(_unary({"outputs": [{"name": "other", "datatype": "BYTES", "data": ["ok"]}]}), cfg, tok)

    typed = KServeV2InferAPIData.from_prompt("hi", options=KServeV2InferConfig(output_datatype=KServeV2DataType.FP32))
    with pytest.raises(InvalidResponseError, match="datatype mismatch"):
        await typed.process_response(_unary({"outputs": [{"name": "out", "datatype": "BYTES", "data": ["ok"]}]}), cfg, tok)

    with pytest.raises(InvalidResponseError, match="data"):
        await data.process_response(_unary({"outputs": [{"name": "out", "datatype": "BYTES"}]}), cfg, tok)


async def test_kserve_v2_generate_unary_request_and_response() -> None:
    opts = KServeV2GenerateConfig(model_version="3", parameters={"exclude_input_in_output": True})
    data = KServeV2GenerateAPIData.from_prompt("hello world", max_tokens=12, options=opts)
    assert data.get_api_type() == APIType.KServeV2Generate

    body = await data.to_request_body("vllm_model", max_tokens=20, ignore_eos=True, streaming=False)
    assert data.get_route() == "/v2/models/vllm_model/versions/3/generate"
    assert body == {
        "text_input": "hello world",
        "parameters": {"exclude_input_in_output": True, "max_tokens": 12, "ignore_eos": True},
    }
    assert data.requested_max_tokens(body) == 12
    assert data.requested_ignore_eos(body) is True

    resp = _unary({"model_name": "vllm_model", "text_output": "alpha beta gamma", "finish_reason": "length"})
    info = await data.process_response(resp, APIConfig(type=APIType.KServeV2Generate, streaming=False), _tokenizer())
    assert info.request_metrics.text.input_tokens == 2
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 3
    assert info.response_metrics.finish_reason == "length"
    assert data.model_response == "alpha beta gamma"


async def test_kserve_v2_generate_streaming_and_reportgen_chunk_content() -> None:
    data = KServeV2GenerateAPIData.from_prompt("hello world", max_tokens=10)
    body = await data.to_request_body("vllm_model", max_tokens=10, ignore_eos=False, streaming=True)
    assert data.get_route() == "/v2/models/vllm_model/generate_stream"
    assert body["parameters"] == {"max_tokens": 10, "stream": True}
    assert data.requested_ignore_eos(body) is None

    chunks = [
        b"data: " + json.dumps({"model_name": "vllm_model", "text_output": "one "}).encode() + b"\n\n",
        b"data: " + json.dumps({"model_name": "vllm_model", "text_output": "two "}).encode() + b"\n\n",
        b"data: " + json.dumps({"model_name": "vllm_model", "text_output": "three"}).encode() + b"\n\n",
    ]
    tok = _tokenizer()
    info = await data.process_response(_streamed(chunks), APIConfig(type=APIType.KServeV2Generate, streaming=True), tok)
    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert info.response_metrics.output_tokens == 3
    assert len(info.response_metrics.output_token_times) == 3
    assert data.model_response == "one two three"
    assert extract_generate_stream_text({"text_output": "hi"}) == "hi"
    assert _chunk_content({"text_output": "hi"}) == "hi"

    metric = RequestLifecycleMetric(
        stage_id=0,
        request_data=json.dumps(body),
        response_data=info.extra_info.get("raw_response", ""),
        info=info,
        error=None,
        start_time=1.0,
        end_time=2.0,
        scheduled_time=1.0,
    )
    correct_streamed_response_metrics(metric, tok)
    assert metric.info.response_metrics is not None
    assert metric.info.response_metrics.output_tokens == 3


async def test_kserve_v2_generate_errors() -> None:
    tok = _tokenizer()
    data = KServeV2GenerateAPIData.from_prompt("hi")
    unary_cfg = APIConfig(type=APIType.KServeV2Generate, streaming=False)
    stream_cfg = APIConfig(type=APIType.KServeV2Generate, streaming=True)

    with pytest.raises(InBandError):
        await data.process_response(_unary({"error": "bad request"}), unary_cfg, tok)
    with pytest.raises(EmptyResponseError):
        await data.process_response(_unary({"text_output": ""}), unary_cfg, tok)
    with pytest.raises(EmptyResponseError):
        await data.process_response(_streamed([b"data: {}\n\n"]), stream_cfg, tok)
    with pytest.raises(InBandError):
        await data.process_response(_streamed([b'data: {"error": "oom"}\n\n']), stream_cfg, tok)


def test_kserve_v2_config_validations() -> None:
    # Valid configs
    APIConfig(type=APIType.KServeV2Infer, kserve_v2_infer=KServeV2InferConfig(input_name="x"))
    APIConfig(type=APIType.KServeV2Generate, streaming=True, kserve_v2_generate=KServeV2GenerateConfig(model_version="1"))

    # Reject streaming on kserve_v2_infer
    with pytest.raises(ValidationError, match="streaming"):
        APIConfig(type=APIType.KServeV2Infer, streaming=True)

    # Reject response_format on both
    with pytest.raises(ValidationError, match="response_format"):
        APIConfig(type=APIType.KServeV2Infer, response_format=ResponseFormat())
    with pytest.raises(ValidationError, match="response_format"):
        APIConfig(type=APIType.KServeV2Generate, response_format=ResponseFormat())

    # Reject options attached to wrong API type
    with pytest.raises(ValidationError, match="kserve_v2_infer"):
        APIConfig(type=APIType.Completion, kserve_v2_infer=KServeV2InferConfig())
    with pytest.raises(ValidationError, match="kserve_v2_generate"):
        APIConfig(type=APIType.Completion, kserve_v2_generate=KServeV2GenerateConfig())

    # Reject unsupported input_datatype, duplicate max_tokens_input_name, slash in model_version
    with pytest.raises(ValidationError, match="input_datatype"):
        KServeV2InferConfig(input_datatype=KServeV2DataType.FP32)
    with pytest.raises(ValidationError, match="max_tokens_input_name"):
        KServeV2InferConfig(input_name="x", max_tokens_input_name="x")
    with pytest.raises(ValidationError, match="model_version"):
        KServeV2InferConfig(model_version="1/2")
    with pytest.raises(ValidationError, match="model_version"):
        KServeV2GenerateConfig(model_version="1/2")

    # Reject triton + prometheus, triton + batch, kserve_v2 + lora_traffic_split
    with pytest.raises(ValidationError, match="triton"):
        Config(
            api=APIConfig(type=APIType.KServeV2Infer),
            server=ModelServerClientConfig(type=ModelServerType.TRITON, base_url="http://localhost:8000", model_name="m"),
            metrics=MetricsClientConfig(type=MetricsClientType.PROMETHEUS),
        )
    with pytest.raises(ValidationError, match="batch"):
        Config(
            api=APIConfig(type=APIType.Completion),
            server=ModelServerClientConfig(type=ModelServerType.TRITON, base_url="http://localhost:8000", model_name="m"),
            load=LoadConfig(type=LoadType.BATCH),
        )
    with pytest.raises(ValidationError, match="lora_traffic_split"):
        Config(
            api=APIConfig(type=APIType.KServeV2Generate),
            load=LoadConfig(lora_traffic_split=[MultiLoRAConfig(name="a", split=1.0)]),
        )


def test_mock_and_synthetic_datagen_kserve_v2() -> None:
    data_cfg = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(type=DistributionType.FIXED, mean=4, min=4, max=4, std_dev=0, total_count=2),
        output_distribution=Distribution(type=DistributionType.FIXED, mean=8, min=8, max=8, std_dev=0, total_count=2),
    )
    # Mock datagen: BYTES infer, INT64 infer, generate
    mock_infer = MockDataGenerator(
        APIConfig(type=APIType.KServeV2Infer, kserve_v2_infer=KServeV2InferConfig(input_name="inp")),
        DataConfig(type=DataGenType.Mock),
        None,
    )
    item = next(mock_infer.get_data())
    assert isinstance(item, KServeV2InferAPIData)
    assert item.input_name == "inp"

    mock_infer_ids = MockDataGenerator(
        APIConfig(type=APIType.KServeV2Infer, kserve_v2_infer=KServeV2InferConfig(input_datatype=KServeV2DataType.INT64)),
        DataConfig(type=DataGenType.Mock),
        None,
    )
    item_ids = next(mock_infer_ids.get_data())
    assert isinstance(item_ids, KServeV2InferAPIData)
    assert item_ids.prompt_token_ids is not None

    mock_gen = MockDataGenerator(
        APIConfig(type=APIType.KServeV2Generate),
        DataConfig(type=DataGenType.Mock),
        None,
    )
    assert isinstance(next(mock_gen.get_data()), KServeV2GenerateAPIData)

    # Synthetic datagen: BYTES infer, INT64 infer, generate
    tok = _tokenizer()
    synth_infer = SyntheticDataGenerator(
        APIConfig(type=APIType.KServeV2Infer, kserve_v2_infer=KServeV2InferConfig(input_datatype=KServeV2DataType.INT64)),
        data_cfg,
        tok,
    )
    lazy_infer = next(synth_infer.get_data())
    assert isinstance(lazy_infer, LazyLoadInferenceAPIData)
    s_item = synth_infer.load_lazy_data(lazy_infer)
    assert isinstance(s_item, KServeV2InferAPIData)
    assert s_item.prompt_token_ids is not None

    synth_gen = SyntheticDataGenerator(APIConfig(type=APIType.KServeV2Generate), data_cfg, tok)
    lazy_gen = next(synth_gen.get_data())
    assert isinstance(lazy_gen, LazyLoadInferenceAPIData)
    assert isinstance(synth_gen.load_lazy_data(lazy_gen), KServeV2GenerateAPIData)
