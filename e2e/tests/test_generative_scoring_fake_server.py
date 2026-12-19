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
"""api.type vllm_generative_scoring from config to report, against a fake vLLM (#976).

llm-d-inference-sim does not serve /generative_scoring, so inference-perf runs
against ``FakeGenerativeScoringServer``
(``tests/required/integration/fake_generative_scoring_server.py``), which
answers in the shape of vLLM's GenerativeScoringResponse with one completion
token per item. The run loads YAML-shaped config with ``data.type: synthetic``
and no ``output_distribution`` (the startup check in ``main.py`` lets scoring
through), sends through the ``vllm`` client and writes the reports.

A correct run sends ``model``, the query, ``item_count`` items and the label
token ids, sizes the query and every item to the configured length as vLLM
tokenizes them (the query with special tokens, the items without), records the
server's usage as sent, and reports request latency with no TTFT, TPOT, ITL or
NTPOT.
"""

import sys
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from utils.accuracy import SUMMARY_REPORT, assert_successful_run, response_metrics
from utils.benchmark import run_benchmark_minimal
from utils.testdata import extract_tarball

# The fake server lives with the integration tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "required" / "integration"))
from fake_generative_scoring_server import FakeGenerativeScoringServer  # noqa: E402

TOKENIZER_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"
INPUT_LEN = 12
ITEM_COUNT = 3
LABEL_TOKEN_IDS = [9454, 2753]
PROMPT_TOKENS = 30
RATE = 2
DURATION = 3
N_REQUESTS = RATE * DURATION

pytestmark = pytest.mark.xdist_group(name="generative_scoring")


# 6 requests of a 12-token query and 3 12-token items, synthetic data without output_distribution, server.type vllm
# -> each a POST /generative_scoring with model, query, 3 items and the label token ids; the query 12 tokens with
# special tokens and each item 12 without; usage kept as sent (30 prompt, 3 completion tokens); request latency
# reported and TTFT, TPOT, ITL and NTPOT not.
@pytest.mark.asyncio
async def test_generative_scoring_from_config_to_report() -> None:
    tokenizer_path = str(extract_tarball(TOKENIZER_TARBALL))
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    async with FakeGenerativeScoringServer(prompt_tokens=PROMPT_TOKENS) as server:
        result = await run_benchmark_minimal(
            {
                "data": {
                    "type": "synthetic",
                    "input_distribution": {"type": "fixed", "min": INPUT_LEN, "max": INPUT_LEN, "mean": INPUT_LEN},
                },
                "load": {"type": "constant", "stages": [{"rate": RATE, "duration": DURATION}], "num_workers": 1},
                "api": {
                    "type": "vllm_generative_scoring",
                    "vllm_generative_scoring": {"label_token_ids": LABEL_TOKEN_IDS, "item_count": ITEM_COUNT},
                },
                "server": {"type": "vllm", "base_url": server.base_url},
                "tokenizer": {"pretrained_model_name_or_path": tokenizer_path},
                "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
            },
            timeout_sec=120,
        )

    entries = assert_successful_run(result, N_REQUESTS)
    assert len(server.served) == N_REQUESTS
    for served in server.served:
        body = served.body
        assert set(body) == {"model", "query", "items", "label_token_ids"}
        assert body["label_token_ids"] == LABEL_TOKEN_IDS
        items = body["items"]
        assert isinstance(items, list) and len(items) == ITEM_COUNT
        assert len(tokenizer(body["query"]).input_ids) == INPUT_LEN
        assert [len(tokenizer(item, add_special_tokens=False).input_ids) for item in items] == [INPUT_LEN] * ITEM_COUNT

    for entry in entries:
        assert response_metrics(entry)["server_usage"]["prompt_tokens"] == PROMPT_TOKENS
        assert response_metrics(entry)["server_usage"]["completion_tokens"] == ITEM_COUNT

    assert result.reports is not None
    latency = result.reports[SUMMARY_REPORT]["successes"]["latency"]
    assert latency["request_latency"]["mean"] > 0
    for key in ("time_to_first_token", "time_per_output_token", "inter_token_latency", "normalized_time_per_output_token"):
        assert latency[key] is None, key
