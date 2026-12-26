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
A concurrent stage ends at `num_requests` or at its `stop_condition`, whichever comes first.

Runs the real CLI with worker processes against llm-d-inference-sim, which
answers every request in the same time, and rebuilds each stage's window from
the send times in the per-request records.

Requires `llm-d-inference-sim` in PATH (see test_llm_d_inference_sim.py). If it
is missing, the tests are skipped automatically.
"""

from typing import Any, Dict, List

import pytest

from utils.accuracy import assert_output_token_accounting, assert_streaming_bookkeeping, assert_successful_run
from utils.benchmark import run_benchmark_minimal
from utils.llm_d_inference_sim import LLMDInferenceSimRunner
from utils.load_shape import inflight_segments, max_inflight, requests_by_stage
from utils.net import get_free_port
from utils.testdata import TEST_E2E_TESTDATA, extract_tarball

TEST_MODEL_NAME = "google/gemma-3-270m"
TEST_MODEL_TARBALL = TEST_E2E_TESTDATA / "models" / "google_gemma-3-270m.tar.gz"

SIM_LATENCY_SEC = 0.2
OUTPUT_TOKENS = 4
# re-tokenizing the sim's words on the client can come out a token or so off what the server counted
CLIENT_RETOKENIZATION_SLACK = 3
CONCURRENCY = 4
TIME_BOUND_SEC = 5
# 50s of work at 4 in flight and 200ms each, so only the time bound can end the stage near 5s
REQUESTS_PAST_THE_BOUND = 1000


# A concurrent-load config of the given stages at 2 workers, pointed at the sim, with per-request records on.
# Each request has 32 input tokens and asks for 4 output tokens.
def _config(sim: LLMDInferenceSimRunner, stages: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "data": {
            "type": "synthetic",
            "input_distribution": {"type": "fixed", "min": 32, "max": 32, "mean": 32},
            "output_distribution": {"type": "fixed", "min": OUTPUT_TOKENS, "max": OUTPUT_TOKENS, "mean": OUTPUT_TOKENS},
        },
        "load": {"type": "concurrent", "stages": stages, "interval": 1, "num_workers": 2},
        "api": {"type": "completion", "streaming": True},
        "server": {
            "type": "vllm",
            "model_name": TEST_MODEL_NAME,
            "base_url": f"http://{sim.host}:{sim.port}",
            "ignore_eos": True,
        },
        "tokenizer": {"pretrained_model_name_or_path": str(extract_tarball(TEST_MODEL_TARBALL))},
        "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
    }


@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
# Three stages at 4 in flight against a sim that answers in 200ms.
# Stage 0, 1000 requests under "t >= 5", stops sending at 5s: about 100 are sent, every one is answered.
# Stage 1, 20 requests under "t >= 120", ends once the 20 are answered. Stage 2, 20 requests and no condition, does too.
async def test_concurrent_stage_ends_at_its_time_bound_or_its_request_count() -> None:
    async with LLMDInferenceSimRunner(
        TEST_MODEL_NAME,
        *("--max-num-seqs", "64"),
        *("--time-to-first-token", f"{int(SIM_LATENCY_SEC * 1000)}ms"),
        *("--inter-token-latency", "0ms"),
        port=get_free_port(),
    ) as sim:
        result = await run_benchmark_minimal(
            _config(
                sim,
                [
                    {
                        "num_requests": REQUESTS_PAST_THE_BOUND,
                        "concurrency_level": CONCURRENCY,
                        "stop_condition": f"t >= {TIME_BOUND_SEC}",
                    },
                    {"num_requests": 20, "concurrency_level": CONCURRENCY, "stop_condition": "t >= 120"},
                    {"num_requests": 20, "concurrency_level": CONCURRENCY},
                ],
            ),
            timeout_sec=100,
        )

    assert result.reports, f"Benchmark did not complete cleanly:\n{result.stdout}"
    counts = []
    for stage in range(3):
        report = result.reports[f"stage_{stage}_lifecycle_metrics.json"]
        assert report["failures"]["count"] == 0, report["failures"]
        counts.append(report["successes"]["count"])
    assert counts[1:] == [20, 20]
    # at most 4 every 200ms for 5s, and well over half of that on a slow machine
    ceiling = CONCURRENCY * (TIME_BOUND_SEC / SIM_LATENCY_SEC + 1)
    assert ceiling / 2 < counts[0] <= ceiling, counts

    entries = assert_successful_run(result, sum(counts))
    for entry in entries:
        assert_output_token_accounting(entry, expected=OUTPUT_TOKENS, tolerance=CLIENT_RETOKENIZATION_SLACK)
        assert_streaming_bookkeeping(entry, expected_chunks=OUTPUT_TOKENS)

    stage_0 = requests_by_stage(entries)[0]
    starts = sorted(float(entry["start_time"]) for entry in stage_0)
    # still sending in the last second before the bound, and nothing after it
    assert TIME_BOUND_SEC - 1 < starts[-1] - starts[0] <= TIME_BOUND_SEC + 0.1, starts[-1] - starts[0]
    assert max_inflight(inflight_segments(stage_0)) <= CONCURRENCY

    validation = result.reports["validation.json"]
    errors = validation["global"]["errors"] + [e for group in validation["reports"].values() for e in group["errors"]]
    assert errors == [], errors
