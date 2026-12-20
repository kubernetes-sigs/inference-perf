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
"""Live check of ``api.type: responses`` against a real vLLM server in CPU mode (#765).

The oracle is the server: vLLM's ``/v1/responses`` must accept the stateless
body inference-perf sends (``input`` items, ``max_output_tokens``,
``store: false``), every request must succeed, and the usage and finish
reason must come from what vLLM returned. Streamed runs must also report
TTFT, TPOT and ITL from the ``response.output_text.delta`` events.

It runs in the default opt-125m pass: the server's chat template serves the
Responses route as it serves ``chat``. Local run:

    e2e/vllm_cpu_server.sh start v0.33.0
    E2E_VLLM_BASE_URL=http://127.0.0.1:8000 \
      pdm run pytest e2e/tests/test_vllm_cpu_responses.py
"""

import pytest

from utils.accuracy import SUMMARY_REPORT, assert_successful_run, response_metrics
from utils.benchmark import run_benchmark_minimal
from utils.net import get_free_port
from utils.vllm_server import VLLMServerRunner

# One worker for all vLLM CPU tests, as in the other test_vllm_cpu_* modules.
pytestmark = pytest.mark.xdist_group(name="vllm-cpu-server")

RATE = 2
DURATION = 5
EXPECTED_REQUESTS = RATE * DURATION

# The finish reasons a Responses run can report: the response's status, or the
# incomplete reason when the output budget ran out.
RESPONSES_FINISH_REASONS = {"completed", "max_output_tokens"}


# 10 requests at 2 per second for 5 s, streamed and not. Every request succeeds
# with the server's input_tokens and output_tokens in its usage, the summary
# counts 10 finish reasons, all a Responses status or incomplete reason, and a
# streamed run also reports TTFT, TPOT and ITL.
@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False], ids=["streaming", "unary"])
@pytest.mark.skipif(not VLLMServerRunner.is_available(), reason="no vLLM server or executable available")
async def test_responses_run_reports_server_usage_and_finish_reasons(streaming: bool) -> None:
    async with VLLMServerRunner(port=get_free_port()) as server:
        result = await run_benchmark_minimal(
            {
                "data": {"type": "mock"},
                "load": {"type": "constant", "stages": [{"rate": RATE, "duration": DURATION}], "num_workers": 2},
                "api": {"type": "responses", "streaming": streaming},
                "server": {"type": "vllm", "model_name": server.model, "base_url": server.base_url, "ignore_eos": True},
                "tokenizer": {"pretrained_model_name_or_path": server.model},
                "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
            },
            timeout_sec=300,
        )

    entries = assert_successful_run(result, EXPECTED_REQUESTS)

    for entry in entries:
        usage = response_metrics(entry)["server_usage"]
        assert usage, "the server reported no usage"
        assert isinstance(usage.get("input_tokens"), int) and usage["input_tokens"] > 0, usage
        assert isinstance(usage.get("output_tokens"), int) and usage["output_tokens"] > 0, usage

    successes = result.reports[SUMMARY_REPORT]["successes"]
    finish_reasons = successes["finish_reasons"]
    assert sum(finish_reasons.values()) == EXPECTED_REQUESTS
    assert set(finish_reasons) <= RESPONSES_FINISH_REASONS, finish_reasons

    if streaming:
        latency = successes["latency"]
        for key in ("time_to_first_token", "time_per_output_token", "inter_token_latency"):
            assert latency.get(key) and latency[key]["mean"] >= 0, f"{key} missing from a streamed run: {latency.get(key)}"
