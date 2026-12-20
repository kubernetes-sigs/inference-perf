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
"""Mooncake trace replay against a real vLLM in CPU mode.

test_mooncake_replay_sim.py checks the request bodies, but llm-d-inference-sim
runs no tokenizer and no prefix cache. Against a real vLLM, with the server's
own tokenizer and its automatic prefix caching (on by default):

- each request's ``usage.prompt_tokens`` is the trace line's input_length and
  its ``usage.completion_tokens`` the line's output_length (ignore_eos)
- requests whose leading hash ids repeat an earlier request's are served from
  vLLM's prefix cache for exactly those tokens: ``vllm:prefix_cache_hits``
  grows by the shared lengths and by nothing else

Each run picks its own ``load.base_seed``, so no earlier request on a shared
server (another run of this test) has cached these prompts. The /metrics delta
assumes no other traffic during the run, which the ``xdist_group`` mark gives.
"""

import json
import random
from pathlib import Path
from typing import Any, Dict, List

import pytest

from utils.accuracy import assert_successful_run, request_body, response_metrics, server_completion_tokens
from utils.benchmark import run_benchmark_minimal
from utils.net import get_free_port
from utils.vllm_server import VLLMServerRunner

pytestmark = pytest.mark.xdist_group(name="vllm-cpu-server")

BLOCK_SIZE = 256

# Four requests 2 s apart. Requests 1 and 3 share their first 2 hash ids (512 tokens) with request 0, request 2
# shares nothing. 512 tokens are whole vLLM blocks for any power-of-two block size up to 512, and every shared
# prefix is shorter than the request's prompt, so vLLM can serve all of it from the cache (it computes at least the
# last prompt token). The output lengths differ, so a report entry names its line.
OFFSETS_MS = [0, 2000, 4000, 6000]
INPUT_TOKENS = [768, 640, 300, 1024]
OUTPUT_TOKENS = [4, 5, 6, 7]
HASH_IDS: List[List[int]] = [[0, 1, 2], [0, 1, 3], [4, 5], [0, 1, 6, 7]]
EXPECTED_HITS = 512 + 512


def write_mooncake_trace(path: Path) -> Path:
    lines = [
        json.dumps({"timestamp": offset, "input_length": n_in, "output_length": n_out, "hash_ids": hash_ids})
        for offset, n_in, n_out, hash_ids in zip(OFFSETS_MS, INPUT_TOKENS, OUTPUT_TOKENS, HASH_IDS, strict=True)
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


# Sum of every sample of one counter family in a /metrics page, with or without the OpenMetrics _total suffix.
def _counter_total(metrics_text: str, base_name: str) -> float:
    total = 0.0
    found = False
    for line in metrics_text.splitlines():
        if not line or line.startswith("#"):
            continue
        sample = line.split("{")[0].split(" ")[0]
        if sample in (base_name, f"{base_name}_total"):
            total += float(line.rsplit(" ", 1)[1])
            found = True
    assert found, f"counter {base_name} not found in /metrics exposition"
    return total


def _cache_config(metrics_text: str) -> str:
    """The vllm:cache_config_info sample, which names enable_prefix_caching and block_size, for failure messages."""
    return next((line for line in metrics_text.splitlines() if line.startswith("vllm:cache_config_info")), "absent")


# The four trace lines on the completions API. Every request's server usage matches its line exactly, and the
# server's prefix cache hits grow by the 512 + 512 tokens requests 1 and 3 share with request 0.
@pytest.mark.asyncio
@pytest.mark.skipif(not VLLMServerRunner.is_available(), reason="no vLLM server or executable available")
async def test_mooncake_replay_matches_server_usage_and_prefix_cache(tmp_path: Path) -> None:
    trace = write_mooncake_trace(tmp_path / "trace.jsonl")
    trace_config = {"file": str(trace), "format": "Mooncake"}
    seed = random.SystemRandom().randrange(1, 2**31)

    async with VLLMServerRunner(port=get_free_port()) as server:
        before = await server.fetch_metrics()

        result = await run_benchmark_minimal(
            {
                "data": {"type": "random", "trace": {**trace_config, "block_size": BLOCK_SIZE}},
                "load": {
                    "type": "trace_replay",
                    "stages": [{"rate": 1, "duration": 1}],
                    "num_workers": 1,
                    "base_seed": seed,
                    "trace": trace_config,
                },
                "api": {"type": "completion", "streaming": True},
                "server": {
                    "type": "vllm",
                    "model_name": server.model,
                    "base_url": server.base_url,
                    "ignore_eos": True,
                },
                "tokenizer": {"pretrained_model_name_or_path": server.model},
                "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
            },
            timeout_sec=300,
        )

        after = await server.fetch_metrics()

    entries = assert_successful_run(result, len(OFFSETS_MS))

    by_line: Dict[int, Dict[str, Any]] = {}
    for entry in entries:
        asked = request_body(entry)["max_tokens"]
        assert asked in OUTPUT_TOKENS, f"max_tokens {asked} is on no trace line"
        by_line[OUTPUT_TOKENS.index(asked)] = entry
    assert sorted(by_line) == list(range(len(OUTPUT_TOKENS))), f"lines sent: {sorted(by_line)}"

    for line, (n_in, n_out) in enumerate(zip(INPUT_TOKENS, OUTPUT_TOKENS, strict=True)):
        usage = response_metrics(by_line[line]).get("server_usage") or {}
        assert usage.get("prompt_tokens") == n_in, f"line {line}: server counted {usage.get('prompt_tokens')} prompt tokens"
        assert server_completion_tokens(by_line[line]) == n_out, f"line {line}: server produced {usage}"

    hits = _counter_total(after, "vllm:prefix_cache_hits") - _counter_total(before, "vllm:prefix_cache_hits")
    assert hits == EXPECTED_HITS, (
        f"prefix cache hits grew by {hits}, expected {EXPECTED_HITS} (seed {seed}); {_cache_config(after)}"
    )
