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
"""
End-to-end integration testing of inference-perf using llm-d-inference-sim[1].

In order for these tests to run, you must have `llm-d-inference-sim` in your
PATH. The GitHub Actions runner will have this, but you may also install it
locally by following llm-d-inference-sim's README or by entering the Nix shell
of this repository (i.e. `nix develop`).

If your local environment is missing `llm-d-inference-sim`, tests here will
automatically be skipped.

[1]: https://github.com/llm-d/llm-d-inference-sim
"""

import os
import re
import pytest
from typing import NotRequired, TypedDict

from utils.llm_d_inference_sim import LLMDInferenceSimRunner
from utils.benchmark import run_benchmark_minimal
from utils.net import get_free_port
from utils.testdata import extract_tarball

TEST_MODEL_NAME = "google/gemma-3-270m"
TEST_MODEL_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"
TEST_SHAREGPT_PATH = os.path.abspath("e2e/testdata/sharegpt.json")


class LoadStage(TypedDict):
    rate: int
    duration: int


class LoadConfig(TypedDict):
    type: str
    stages: list[LoadStage]
    num_workers: int
    interval: NotRequired[int]


@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
@pytest.mark.parametrize(
    "data",
    [
        pytest.param(
            {
                "type": "mock",
            },
            id="data_mock",
        ),
        pytest.param(
            {
                "type": "shareGPT",
                "path": TEST_SHAREGPT_PATH,
            },
            id="data_sharegpt_mock",
        ),
        pytest.param(
            {
                "type": "shareGPT",
                # omitted to use hf_sharegpt_datagen.py default
            },
            id="data_sharegpt_default",
        ),
        pytest.param(
            {
                "type": "shared_prefix",
                "shared_prefix": {
                    "num_groups": 256,
                    "num_prompts_per_group": 16,
                    "system_prompt_len": 512,
                    "question_len": 256,
                    "output_len": 256,
                },
            },
            id="data_shared_prefix",
        ),
    ],
)
@pytest.mark.parametrize(
    "load",
    [
        pytest.param(
            {
                "type": "constant",
                "stages": [{"rate": 1, "duration": 5}],
                "num_workers": 2,
            },
            id="load_constant_slow",
        ),
        pytest.param(
            {
                "type": "constant",
                "interval": 2,
                "stages": [{"rate": 1, "duration": 5}, {"rate": 2, "duration": 5}],
                "num_workers": 2,
            },
            id="load_constant_slow_two_stages",
        ),
        pytest.param(
            {
                "type": "constant",
                "stages": [{"rate": 100, "duration": 5}],
                "num_workers": 2,
            },
            id="load_constant_fast",
        ),
    ],
)
# Every data source and load shape must produce the configured request count
# and a summary containing successful responses.
async def test_completion_successful_run(data: dict[str, object], load: LoadConfig) -> None:
    """
    Very simple inference-perf integration test that ensures a wide range of
    vLLM benchmarking configurations can run successfully.
    """
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)

    async with LLMDInferenceSimRunner(model_name, port=get_free_port()) as sim:
        result = await run_benchmark_minimal(
            {
                "data": data,
                "load": load,
                "api": {
                    "type": "completion",
                    "streaming": True,
                },
                "server": {
                    "type": "vllm",
                    "model_name": model_name,
                    "base_url": f"http://{sim.host}:{sim.port}",
                    "ignore_eos": True,
                },
                "tokenizer": {
                    "pretrained_model_name_or_path": str(model_path),
                },
                "report": {
                    "request_lifecycle": {
                        "summary": True,
                        "per_stage": True,
                        "per_request": True,
                    },
                },
            }
        )

    assert result.success, "Benchmark failed"
    assert result.reports, "No reports generated from benchmark"

    requests_report = result.reports["per_request_lifecycle_metrics.json"]
    expect_requests_report_num = sum([stage["duration"] * stage["rate"] for stage in load["stages"]])
    assert requests_report and len(requests_report) == expect_requests_report_num, "Unexpected number of requests in report"

    summary_report = result.reports["summary_lifecycle_metrics.json"]
    assert summary_report, "Missing summary report"
    assert summary_report["successes"]["count"] > 1


@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
# A five-request chat benchmark must report input tokens and 30 server output tokens.
async def test_chat_successful_run() -> None:
    """
    Integration test for Chat API that verifies request and response lengths.
    """
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)

    load = {
        "type": "constant",
        "stages": [{"rate": 1, "duration": 5}],
        "num_workers": 1,
    }

    async with LLMDInferenceSimRunner(model_name, port=get_free_port()) as sim:
        result = await run_benchmark_minimal(
            {
                "data": {"type": "mock"},
                "load": load,
                "api": {
                    "type": "chat",
                    "streaming": True,
                },
                "server": {
                    "type": "vllm",
                    "model_name": model_name,
                    "base_url": f"http://{sim.host}:{sim.port}",
                    "ignore_eos": True,
                },
                "tokenizer": {
                    "pretrained_model_name_or_path": str(model_path),
                },
                "report": {
                    "request_lifecycle": {
                        "summary": True,
                        "per_stage": True,
                        "per_request": True,
                    },
                },
            }
        )

    assert result.success, "Benchmark failed"
    assert result.reports, "No reports generated from benchmark"

    requests_report = result.reports["per_request_lifecycle_metrics.json"]
    assert requests_report, "Missing per-request report"

    for request in requests_report:
        # Verify input tokens (from 'mock prompt i'). Lives on the typed metrics
        # struct after the InferenceInfo refactor — see PR #450.
        assert request["info"]["request_metrics"]["text"]["input_tokens"] > 0, "Input tokens should be greater than 0"
        # Verify output tokens (default max_completion_tokens is 30). The
        # client-side per-chunk re-tokenization in response_metrics.output_tokens
        # is known to drift (HF tokenizer add_special_tokens=True default
        # injects BOS/EOS per call), so assert against the server's
        # authoritative count from stream_options.include_usage instead.
        response_metrics = request["info"]["response_metrics"]
        assert response_metrics is not None, "Missing response_metrics on successful streaming request"
        server_usage = response_metrics["server_usage"]
        assert server_usage is not None, "Missing server_usage; expected with stream_options.include_usage=true"
        completion_tokens = server_usage["completion_tokens"]
        assert completion_tokens == 30, f"Expected 30 output tokens, got {completion_tokens}"


@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
@pytest.mark.parametrize("request_id_header_key", [None, ""], ids=["default", "off"])
# A three-request streaming chat benchmark against a simulator that builds its own ID from x-request-id. By default
# each entry carries a 32-hex request_id and server_request_id "chatcmpl-<request_id>"; with api.request_id_header_key
# "", no request_id and a server_request_id starting "chatcmpl-".
async def test_request_ids_reported(request_id_header_key: str | None) -> None:
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)

    api: dict[str, object] = {"type": "chat", "streaming": True}
    if request_id_header_key is not None:
        api["request_id_header_key"] = request_id_header_key

    async with LLMDInferenceSimRunner(model_name, "--enable-request-id-headers", port=get_free_port()) as sim:
        result = await run_benchmark_minimal(
            {
                "data": {"type": "mock"},
                "load": {"type": "constant", "stages": [{"rate": 1, "duration": 3}], "num_workers": 1},
                "api": api,
                "server": {
                    "type": "vllm",
                    "model_name": model_name,
                    "base_url": f"http://{sim.host}:{sim.port}",
                    "ignore_eos": True,
                },
                "tokenizer": {
                    "pretrained_model_name_or_path": str(model_path),
                },
                "report": {"request_lifecycle": {"summary": True, "per_request": True}},
            }
        )

    assert result.success, "Benchmark failed"
    assert result.reports, "No reports generated from benchmark"
    requests_report = result.reports["per_request_lifecycle_metrics.json"]
    assert requests_report and len(requests_report) == 3, "Unexpected number of requests in report"

    for request in requests_report:
        assert request.get("error") is None, f"Request failed: {request.get('error')}"
        if request_id_header_key == "":
            assert "request_id" not in request
            assert request["server_request_id"].startswith("chatcmpl-")
        else:
            assert re.fullmatch(r"[0-9a-f]{32}", request["request_id"])
            assert request["server_request_id"] == f"chatcmpl-{request['request_id']}"
