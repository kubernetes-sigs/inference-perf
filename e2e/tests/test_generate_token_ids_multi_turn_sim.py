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
"""shared_prefix multi-turn sessions on api.type vllm_generate, from config to report against llm-d-inference-sim (#649).

In echo mode the sim answers with the prompt's own ids. Every request here asks for 64 tokens, more than its
prompt holds, with ignore_eos off, so each response is exactly the ids its request sent: a ground truth known
without a tokenizer on either side. No echo is cut or padded: llm-d-inference-sim v1.0.0, the version flake.nix
pins, crashes when it cuts or pads the echo of a prompt given as token ids (llm-d/llm-d-inference-sim#821, fixed
in v1.0.1).

Two sessions share one 8-id prefix and take 3 turns each. A first turn sends the prefix and the session's 4
question ids. Each later turn must send exactly the ids the turn before it sent, then the ids returned for it,
then its own 4 question ids: 12, 28, then 60 ids. That is the prefix the server read and generated, with nothing
decoded or re-tokenized in between.
"""

import json
from collections import defaultdict
from typing import Any, Dict, List

import pytest

from utils.accuracy import assert_successful_run, client_output_tokens, request_body, response_metrics
from utils.benchmark import BenchmarkResult, run_benchmark_minimal
from utils.llm_d_inference_sim import LLMDInferenceSimRunner
from utils.net import get_free_port
from utils.testdata import extract_tarball

TEST_MODEL_NAME = "google/gemma-3-270m"
TEST_MODEL_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"
PREFIX_LEN = 8
QUESTION_LEN = 4
OUTPUT_LEN = 64
SESSIONS = 2
TURNS = 3


# Runs 2 sessions of 3 turns each (6 requests, 2 at a time) of shared_prefix multi-turn on vllm_generate against
# the sim in echo mode, streamed or unary.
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
                    "type": "shared_prefix",
                    "shared_prefix": {
                        "num_groups": 1,
                        "num_prompts_per_group": SESSIONS,
                        "system_prompt_len": PREFIX_LEN,
                        "question_len": QUESTION_LEN,
                        "output_len": OUTPUT_LEN,
                        "enable_multi_turn_chat": True,
                    },
                },
                "load": {
                    "type": "concurrent",
                    "stages": [{"num_requests": SESSIONS * TURNS, "concurrency_level": SESSIONS}],
                    "num_workers": 1,
                },
                "server": {
                    "type": "vllm",
                    "model_name": TEST_MODEL_NAME,
                    "base_url": f"http://{sim.host}:{sim.port}",
                    "ignore_eos": False,
                },
                "tokenizer": {"pretrained_model_name_or_path": str(model_path)},
                "report": {"request_lifecycle": {"summary": True, "per_stage": False, "per_request": True}},
            },
            timeout_sec=180,
        )


# The ids a request got back: every streamed chunk's ids in order, or the unary body's.
def _returned_token_ids(entry: Dict[str, Any], streaming: bool) -> List[int]:
    if streaming:
        chunks = [json.loads(chunk) for chunk in response_metrics(entry)["response_chunks"]]
        return [token_id for chunk in chunks for token_id in chunk["choices"][0]["token_ids"]]
    return list(json.loads(entry["response"])["choices"][0]["token_ids"])


# 6 requests, streamed or unary -> 2 sessions of rounds 1, 2 and 3. In each session turn 1 sends 12 ids that
# start with the 8 ids both sessions share, and every later turn sends the ids of the turn before it, then the
# ids returned for it (that turn's whole prompt, from the echo), then 4 more. Each request asks for 64 tokens
# with ignore_eos off and reports the ids it sent as both its input and its output tokens.
@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "unary"])
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
async def test_each_turn_sends_the_turn_before_it_then_the_ids_returned_for_it(streaming: bool) -> None:
    entries = assert_successful_run(await _run(streaming), SESSIONS * TURNS)

    turns: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for entry in entries:
        extra_info = entry["info"]["extra_info"]
        turns[extra_info["user_session"]][extra_info["chat_round"]] = entry
    assert len(turns) == SESSIONS
    assert all(sorted(rounds) == [1, 2, 3] for rounds in turns.values())

    prefixes = set()
    for rounds in turns.values():
        sent = [list(request_body(rounds[r])["token_ids"]) for r in (1, 2, 3)]
        returned = [_returned_token_ids(rounds[r], streaming) for r in (1, 2, 3)]
        assert [len(ids) for ids in sent] == [12, 28, 60]
        prefixes.add(tuple(sent[0][:PREFIX_LEN]))
        for k in range(TURNS):
            assert returned[k] == sent[k]
            sampling_params = request_body(rounds[k + 1])["sampling_params"]
            assert (sampling_params["max_tokens"], sampling_params["ignore_eos"]) == (OUTPUT_LEN, False)
            assert rounds[k + 1]["info"]["request_metrics"]["text"]["input_tokens"] == len(sent[k])
            assert client_output_tokens(rounds[k + 1]) == len(sent[k])
        for k in range(TURNS - 1):
            assert sent[k + 1][: 2 * len(sent[k])] == sent[k] + returned[k]
    assert len(prefixes) == 1
