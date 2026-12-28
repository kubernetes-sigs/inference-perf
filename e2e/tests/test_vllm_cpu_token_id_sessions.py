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
"""A multi-turn session on /v1/completions hits a real vLLM's prefix cache for the tokens vLLM generated (#649).

With ``api.return_token_ids`` a session appends the ids vLLM returned, so turn 2 sends exactly the ids vLLM read and
generated on turn 1. Turn 1 sends 128 ids and generates 257. vLLM computes all of them but the last one generated, 384
tokens, which are whole blocks for any power-of-two block size up to 128. Its automatic prefix caching (on by default)
keeps them, so ``vllm:prefix_cache_hits`` grows by 384 on turn 2: the 128 sent and 256 generated.

Each run picks its own seed, so no earlier request on a shared server has cached its prompts. The /metrics delta
assumes no other traffic during the run, which the ``xdist_group`` mark gives.
"""

import json
import random

import pytest

from utils.accuracy import assert_successful_run, request_body, response_metrics
from utils.benchmark import run_benchmark_minimal
from utils.net import get_free_port
from utils.vllm_server import VLLMServerRunner

pytestmark = pytest.mark.xdist_group(name="vllm-cpu-server")

PREFIX_LEN = 96
QUESTION_LEN = 32
OUTPUT_LEN = 257
EXPECTED_HITS = PREFIX_LEN + QUESTION_LEN + OUTPUT_LEN - 1


# The prefix cache hit tokens a /metrics page counts, with or without the OpenMetrics _total suffix.
def _prefix_cache_hits(metrics_text: str) -> float:
    names = ("vllm:prefix_cache_hits", "vllm:prefix_cache_hits_total")
    samples = [line for line in metrics_text.splitlines() if line.split("{")[0].split(" ")[0] in names]
    assert samples, "vllm:prefix_cache_hits not found in /metrics exposition"
    return sum(float(sample.rsplit(" ", 1)[1]) for sample in samples)


# One session, two turns -> turn 1 sends 128 ids and gets 257 back; turn 2 sends those 385 and 32 of its own, vLLM
# counts all 417 as they are, and its prefix cache hits grow by 384.
@pytest.mark.asyncio
@pytest.mark.skipif(not VLLMServerRunner.is_available(), reason="no vLLM server or executable available")
async def test_the_second_turn_hits_the_prefix_cache_for_the_generated_tokens() -> None:
    seed = random.SystemRandom().randrange(1, 2**31)
    async with VLLMServerRunner(port=get_free_port()) as server:
        before = await server.fetch_metrics()
        result = await run_benchmark_minimal(
            {
                "data": {
                    "type": "shared_prefix",
                    "shared_prefix": {
                        "num_groups": 1,
                        "num_prompts_per_group": 1,
                        "system_prompt_len": PREFIX_LEN,
                        "question_len": QUESTION_LEN,
                        "output_len": OUTPUT_LEN,
                        "enable_multi_turn_chat": True,
                        "seed": seed,
                    },
                },
                "load": {
                    "type": "concurrent",
                    "stages": [{"num_requests": 2, "concurrency_level": 1}],
                    "num_workers": 1,
                },
                "api": {"type": "completion", "streaming": True, "return_token_ids": True},
                "server": {
                    "type": "vllm",
                    "model_name": server.model,
                    "base_url": server.base_url,
                    "ignore_eos": True,
                },
                "tokenizer": {"pretrained_model_name_or_path": server.model},
                "report": {"request_lifecycle": {"summary": True, "per_stage": False, "per_request": True}},
            },
            timeout_sec=300,
        )
        after = await server.fetch_metrics()

    first, second = sorted(assert_successful_run(result, 2), key=lambda entry: entry["info"]["extra_info"]["chat_round"])
    chunks = [json.loads(chunk) for chunk in response_metrics(first)["response_chunks"]]
    generated = [token_id for chunk in chunks for token_id in chunk["choices"][0]["token_ids"]]
    turn_1 = request_body(first)["prompt"] + generated
    turn_2 = request_body(second)["prompt"]
    assert (len(generated), len(turn_1), len(turn_2)) == (257, 385, 417)
    assert turn_2[: len(turn_1)] == turn_1
    assert response_metrics(second)["server_usage"]["prompt_tokens"] == 417

    hits = _prefix_cache_hits(after) - _prefix_cache_hits(before)
    config = next((line for line in after.splitlines() if line.startswith("vllm:cache_config_info")), "no cache_config_info")
    assert hits == EXPECTED_HITS, f"prefix cache hits grew by {hits}, expected {EXPECTED_HITS} (seed {seed}); {config}"
