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
"""Live check of ``api.type: pooling`` against a real vLLM server in CPU mode (#975).

The oracle is the server: vLLM's ``/pooling`` must accept the body
inference-perf sends (``model`` and ``input``, no ``task``), and the
per-request record must match the outputs vLLM returned. For a sequence-level
model each request records one output (``outputs``) of the model's hidden size
(``elements``) under ``info.response_metrics``, with its shape for ``float``
and its size in bytes for ``base64``, keeps only ``model`` and ``usage`` of the
body, and reports request latency with no TTFT, TPOT, ITL or NTPOT.

The config has no ``data.output_distribution``, which only the types that
generate nothing may leave out, so the run also covers that allowlist in
``main.py``.

A pooling model is needed. In spawned mode the test starts ``POOLING_MODEL``.
Against an external server (``E2E_VLLM_BASE_URL``) it runs only when the
served model is in ``POOLING_MODELS``, so the default opt-125m pass skips it.
The ``pooling-models-e2e`` CI job serves ``POOLING_MODEL`` and fails if it skips.
Local run:

    VLLM_MODEL=intfloat/e5-small-v2 VLLM_CHAT_TEMPLATE= VLLM_MAX_MODEL_LEN=512 \
      e2e/vllm_cpu_server.sh start v0.33.0
    E2E_VLLM_BASE_URL=http://127.0.0.1:8000 \
      pdm run pytest e2e/tests/test_vllm_cpu_pooling.py
"""

import json
from typing import AsyncIterator, Dict

import pytest

from utils.accuracy import SUMMARY_REPORT, assert_successful_run, response_metrics
from utils.benchmark import run_benchmark_minimal
from utils.net import get_free_port
from utils.vllm_server import VLLMServerRunner

# One worker for all vLLM CPU tests, as in the other test_vllm_cpu_* modules.
pytestmark = pytest.mark.xdist_group(name="vllm-cpu-server")

# Sequence-level pooling models by served id, with the size of the one
# vector each input gets back (the model's hidden size).
POOLING_MODELS: Dict[str, int] = {"intfloat/e5-small-v2": 384}
POOLING_MODEL = "intfloat/e5-small-v2"
# e5-small-v2 is a BERT model with 512 positions.
MAX_MODEL_LEN = 512

RATE = 2
DURATION = 5
EXPECTED_REQUESTS = RATE * DURATION


@pytest.fixture(scope="module")
async def pooling_server() -> AsyncIterator[VLLMServerRunner]:
    async with VLLMServerRunner(
        POOLING_MODEL, port=get_free_port(), max_model_len=MAX_MODEL_LEN, chat_template=None
    ) as server:
        yield server


# 10 pooling requests of 32 synthetic tokens each, at 2 per second for 5 s,
# with no output_distribution, once per JSON encoding. Every request succeeds
# and records one output of the model's hidden size: its shape for float, 4
# bytes per value (float32, the server's default) for base64. The stored body
# keeps only model and usage, and the summary has request latency and no TTFT,
# TPOT, ITL or NTPOT.
@pytest.mark.asyncio
@pytest.mark.skipif(not VLLMServerRunner.is_available(), reason="no vLLM server or executable available")
@pytest.mark.parametrize("encoding", ["float", "base64"])
async def test_pooling_records_vector_shape_and_request_latency(pooling_server: VLLMServerRunner, encoding: str) -> None:
    if pooling_server.model not in POOLING_MODELS:
        pytest.skip(f"{pooling_server.model} is not a pooling model this test knows ({sorted(POOLING_MODELS)})")

    result = await run_benchmark_minimal(
        {
            "data": {
                "type": "synthetic",
                "input_distribution": {"type": "fixed", "min": 32, "max": 32, "mean": 32},
            },
            "load": {"type": "constant", "stages": [{"rate": RATE, "duration": DURATION}], "num_workers": 2},
            "api": {"type": "pooling", "streaming": False, "pooling": {"encoding_format": encoding}},
            "server": {"type": "vllm", "model_name": pooling_server.model, "base_url": pooling_server.base_url},
            "tokenizer": {"pretrained_model_name_or_path": pooling_server.model},
            "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
        },
        timeout_sec=300,
    )

    entries = assert_successful_run(result, EXPECTED_REQUESTS)

    hidden = POOLING_MODELS[pooling_server.model]
    shapes, size = ([[hidden]], None) if encoding == "float" else (None, 4 * hidden)
    for entry in entries:
        metrics = response_metrics(entry)
        assert (metrics["outputs"], metrics["elements"]) == (1, hidden)
        assert (metrics["shapes"], metrics["bytes"]) == (shapes, size)
        assert set(json.loads(entry["response"])) == {"model", "usage"}

    latency = result.reports[SUMMARY_REPORT]["successes"]["latency"]
    assert latency["request_latency"]["mean"] > 0
    for key in ("time_to_first_token", "time_per_output_token", "inter_token_latency", "normalized_time_per_output_token"):
        assert latency.get(key) is None, f"{key} reported for a pooling run: {latency.get(key)}"
