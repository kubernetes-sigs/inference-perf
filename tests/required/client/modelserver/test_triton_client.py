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
"""Tests for TritonModelServerClient over KServe v2 HTTP endpoints."""

import json
from typing import List, Tuple
from unittest.mock import MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from inference_perf.apis import (
    KServeV2GenerateAPIData,
    KServeV2InferAPIData,
    StreamedResponseMetrics,
    UnaryResponseMetrics,
)
from inference_perf.client.modelserver.metrics import BaseMetrics
from inference_perf.client.modelserver.triton_client import TritonModelServerClient
from inference_perf.config import APIConfig, APIType, KServeV2InferConfig, WaitFor
from inference_perf.metrics.request_collector import LocalRequestMetricCollector


def _mock_tokenizer() -> MagicMock:
    tok = MagicMock()
    tok.count_tokens = lambda text, **kwargs: len(text.split())
    return tok


def test_triton_client_requires_model_name() -> None:
    collector = LocalRequestMetricCollector()
    with pytest.raises(ValueError, match="server.model_name"):
        TritonModelServerClient(
            collector,
            api_config=APIConfig(type=APIType.KServeV2Infer),
            uri="http://localhost:8000",
            model_name=None,
            tokenizer_config=None,
            max_tcp_connections=10,
            additional_filters=[],
            wait_for=WaitFor.NONE,
        )


def test_triton_client_metadata_and_supported_apis() -> None:
    collector = LocalRequestMetricCollector()
    with patch("inference_perf.client.modelserver.openai_client.CustomTokenizer", return_value=_mock_tokenizer()):
        client = TritonModelServerClient(
            collector,
            api_config=APIConfig(type=APIType.KServeV2Infer),
            uri="http://localhost:8000",
            model_name="llama3",
            tokenizer_config=None,
            max_tcp_connections=10,
            additional_filters=[],
            wait_for=WaitFor.NONE,
        )
    assert client.readiness_route == "/v2/health/ready"
    assert client.get_supported_apis() == [APIType.KServeV2Infer, APIType.KServeV2Generate]
    assert type(client.get_prometheus_metric_metadata()) is BaseMetrics


async def test_triton_client_end_to_end_infer_and_generate() -> None:
    seen: List[Tuple[str, dict[str, object]]] = []

    async def health(request: web.Request) -> web.Response:
        return web.Response(status=200)

    async def infer(request: web.Request) -> web.Response:
        body = await request.json()
        seen.append((request.path, body))
        return web.json_response(
            {
                "model_name": request.match_info["model"],
                "outputs": [{"name": "text_output", "datatype": "BYTES", "shape": [1], "data": ["hello back"]}],
            }
        )

    async def generate(request: web.Request) -> web.Response:
        body = await request.json()
        seen.append((request.path, body))
        return web.json_response({"model_name": request.match_info["model"], "text_output": "unary reply"})

    async def generate_stream(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        seen.append((request.path, body))
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for token in ("stream ", "reply"):
            payload = json.dumps({"model_name": request.match_info["model"], "text_output": token})
            await resp.write(f"data: {payload}\n\n".encode())
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_get("/v2/health/ready", health)
    app.router.add_post("/v2/models/{model}/infer", infer)
    app.router.add_post("/v2/models/{model}/generate", generate)
    app.router.add_post("/v2/models/{model}/generate_stream", generate_stream)

    async with TestServer(app) as server:
        base_url = f"http://{server.host}:{server.port}"
        with patch("inference_perf.client.modelserver.openai_client.CustomTokenizer", return_value=_mock_tokenizer()):
            # 1. /v2/models/{model}/infer
            c_infer = LocalRequestMetricCollector()
            infer_client = TritonModelServerClient(
                c_infer,
                api_config=APIConfig(type=APIType.KServeV2Infer, kserve_v2_infer=KServeV2InferConfig(input_name="prompt")),
                uri=base_url,
                model_name="demo",
                tokenizer_config=None,
                max_tcp_connections=4,
                additional_filters=[],
                wait_for=WaitFor.NONE,
            )
            sess = infer_client.new_session()
            try:
                await sess.process_request(
                    KServeV2InferAPIData.from_prompt("ping", options=KServeV2InferConfig(input_name="prompt")),
                    stage_id=0,
                    scheduled_time=0.0,
                )
            finally:
                await sess.close()
            m_infer = c_infer.get_metrics()[0]
            assert m_infer.error is None
            assert isinstance(m_infer.info.response_metrics, UnaryResponseMetrics)
            assert m_infer.info.response_metrics.output_tokens == 2

            # 2. /v2/models/{model}/generate (unary)
            c_gen = LocalRequestMetricCollector()
            gen_client = TritonModelServerClient(
                c_gen,
                api_config=APIConfig(type=APIType.KServeV2Generate, streaming=False),
                uri=base_url,
                model_name="demo",
                tokenizer_config=None,
                max_tcp_connections=4,
                additional_filters=[],
                wait_for=WaitFor.NONE,
            )
            sess = gen_client.new_session()
            try:
                await sess.process_request(
                    KServeV2GenerateAPIData.from_prompt("ping", max_tokens=8), stage_id=0, scheduled_time=0.0
                )
            finally:
                await sess.close()
            m_gen = c_gen.get_metrics()[0]
            assert m_gen.error is None
            assert isinstance(m_gen.info.response_metrics, UnaryResponseMetrics)
            assert m_gen.info.response_metrics.output_tokens == 2

            # 3. /v2/models/{model}/generate_stream (streaming)
            c_stream = LocalRequestMetricCollector()
            stream_client = TritonModelServerClient(
                c_stream,
                api_config=APIConfig(type=APIType.KServeV2Generate, streaming=True),
                uri=base_url,
                model_name="demo",
                tokenizer_config=None,
                max_tcp_connections=4,
                additional_filters=[],
                wait_for=WaitFor.NONE,
            )
            sess = stream_client.new_session()
            try:
                await sess.process_request(
                    KServeV2GenerateAPIData.from_prompt("ping", max_tokens=8), stage_id=0, scheduled_time=0.0
                )
            finally:
                await sess.close()
            m_stream = c_stream.get_metrics()[0]
            assert m_stream.error is None
            assert isinstance(m_stream.info.response_metrics, StreamedResponseMetrics)
            assert m_stream.info.response_metrics.output_tokens == 2
            assert len(m_stream.info.response_metrics.output_token_times) == 2

    assert [p for p, _ in seen] == [
        "/v2/models/demo/infer",
        "/v2/models/demo/generate",
        "/v2/models/demo/generate_stream",
    ]
