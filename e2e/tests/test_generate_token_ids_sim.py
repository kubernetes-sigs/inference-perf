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
"""api.type vllm_generate from config to report against llm-d-inference-sim (#971).

The sim serves vLLM's /inference/v1/generate: token ids in, token ids out. In
echo mode it answers with the prompt's own ids, cut to ``max_tokens`` or,
under ``ignore_eos``, padded up to it. Every request here asks for as many
output tokens as its prompt has ids, so each response is exactly the ids that
request sent. That is a ground truth the test knows without a tokenizer on
either side.

A correct run sends N ids per request, reads the same N ids back in order,
and reports N input and N output tokens. Streamed, the sim sends one id per
chunk, so the report has N chunk times and N token times, the client count
matches the server's ``usage.completion_tokens`` exactly, and every request
counts under ``requests_with_token_ids``. The sim's unary body carries no
``usage``, so there both counts come from the ids alone.
"""

import json
from typing import Any, Dict, List

import pytest

from utils.accuracy import (
    SUMMARY_REPORT,
    assert_output_token_accounting,
    assert_streaming_bookkeeping,
    assert_successful_run,
    client_output_tokens,
    request_body,
    response_metrics,
)
from utils.benchmark import BenchmarkResult, run_benchmark_minimal
from utils.llm_d_inference_sim import LLMDInferenceSimRunner
from utils.net import get_free_port
from utils.testdata import extract_tarball

TEST_MODEL_NAME = "google/gemma-3-270m"
TEST_MODEL_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"
# Ids per prompt, and the output length asked for. Equal, so the echo is neither cut nor padded,
# whether or not the sim version reads ignore_eos from sampling_params.
N_TOKENS = 16
RATE = 2
DURATION = 3
N_REQUESTS = RATE * DURATION


# Pins every request's length to `tokens` through the random datagen's
# distribution (a degenerate distribution: min == max == mean).
def _exact_length_distribution(tokens: int) -> Dict[str, int]:
    return {"min": tokens, "max": tokens, "mean": tokens, "std_dev": 0, "total_count": 100}


# Runs 6 vllm_generate requests (rate 2 for 3s) of 16 random token ids each, with 16 output tokens asked
# for, against the sim in echo mode, streamed or unary.
async def _run(streaming: bool) -> BenchmarkResult:
    model_path = extract_tarball(TEST_MODEL_TARBALL)
    async with LLMDInferenceSimRunner(
        TEST_MODEL_NAME,
        *("--mode", "echo"),
        *("--time-to-first-token", "20ms"),
        *("--inter-token-latency", "5ms"),
        port=get_free_port(),
    ) as sim:
        return await run_benchmark_minimal(
            {
                "api": {"type": "vllm_generate", "streaming": streaming},
                "data": {
                    "type": "random",
                    "input_distribution": _exact_length_distribution(N_TOKENS),
                    "output_distribution": _exact_length_distribution(N_TOKENS),
                },
                "load": {"type": "constant", "stages": [{"rate": RATE, "duration": DURATION}], "num_workers": 1},
                "server": {
                    "type": "vllm",
                    "model_name": TEST_MODEL_NAME,
                    "base_url": f"http://{sim.host}:{sim.port}",
                    "ignore_eos": True,
                },
                "tokenizer": {"pretrained_model_name_or_path": str(model_path)},
                "report": {"request_lifecycle": {"summary": True, "per_stage": False, "per_request": True}},
            },
            timeout_sec=120,
        )


# The token ids a request sent. Fails unless the body carries exactly 16 integer ids, the model name, and
# the output length and ignore_eos inside sampling_params, with detokenize off.
def _sent_token_ids(entry: Dict[str, Any]) -> List[int]:
    body = request_body(entry)
    assert body["model"] == TEST_MODEL_NAME
    assert body["sampling_params"] == {"max_tokens": N_TOKENS, "ignore_eos": True, "detokenize": False}
    token_ids = body["token_ids"]
    assert len(token_ids) == N_TOKENS and all(isinstance(token_id, int) for token_id in token_ids), token_ids
    return list(token_ids)


# 6 streamed requests of 16 ids each -> every stream returns the 16 ids its request sent, one per chunk;
# 16 input and 16 output tokens per request on both sides, 16 token times, no count mismatch, every
# request counted as having returned token ids, and a TTFT and TPOT in the summary.
@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
async def test_streamed_token_ids_from_config_to_report() -> None:
    result = await _run(streaming=True)
    entries = assert_successful_run(result, N_REQUESTS)

    for entry in entries:
        sent = _sent_token_ids(entry)
        assert request_body(entry)["stream_options"] == {"include_usage": True}
        metrics = response_metrics(entry)
        chunks = [json.loads(chunk) for chunk in metrics["response_chunks"]]
        assert [token_id for chunk in chunks for token_id in chunk["choices"][0]["token_ids"]] == sent
        assert metrics["token_ids_returned"] is True
        assert metrics["server_usage"]["prompt_tokens"] == N_TOKENS
        assert entry["info"]["request_metrics"]["text"]["input_tokens"] == N_TOKENS
        assert_output_token_accounting(entry, expected=N_TOKENS)
        assert_streaming_bookkeeping(entry, expected_chunks=N_TOKENS, expected_token_times=N_TOKENS)

    assert result.reports is not None
    summary = result.reports[SUMMARY_REPORT]["successes"]
    assert summary["requests_with_token_ids"] == N_REQUESTS
    assert summary["token_count_mismatches"] == 0
    assert summary["latency"]["time_to_first_token"]["mean"] > 0
    assert summary["latency"]["time_per_output_token"]["mean"] > 0


# 6 unary requests of 16 ids each -> every body returns the 16 ids its request sent; with no usage in the
# sim's unary body, 16 input tokens come from the ids sent and 16 output tokens from the ids returned.
@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
async def test_unary_token_ids_from_config_to_report() -> None:
    entries = assert_successful_run(await _run(streaming=False), N_REQUESTS)

    for entry in entries:
        sent = _sent_token_ids(entry)
        assert "stream_options" not in request_body(entry)
        assert json.loads(entry["response"])["choices"][0]["token_ids"] == sent
        assert entry["info"]["request_metrics"]["text"]["input_tokens"] == N_TOKENS
        assert client_output_tokens(entry) == N_TOKENS
