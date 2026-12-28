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
"""Multi-turn sessions on /v1/responses from config to report, resent and chained, against a fake server (#765).

llm-d-inference-sim does not store responses, so the runs go to ``FakeResponsesServer``
(``tests/required/integration/fake_responses_server.py``), which keeps conversations as vLLM does with
``VLLM_ENABLE_RESPONSES_API_STORE=1``.
"""

import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from utils.accuracy import assert_successful_run
from utils.benchmark import run_benchmark_minimal
from utils.testdata import extract_tarball

# The fake server lives with the integration tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "required" / "integration"))
from fake_responses_server import FakeResponsesServer, Served  # noqa: E402

TOKENIZER_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"
SESSIONS = 4
TURNS = 3


# Runs 4 sessions (2 prefixes, 2 sessions each) of 3 turns, 4 at a time on 2 workers, with the same seed each time.
# Returns what the server got and the per-request report.
async def _run(stateful: bool) -> Tuple[List[Served], List[Dict[str, Any]]]:
    sessions = {"num_groups": 2, "num_prompts_per_group": SESSIONS // 2, "enable_multi_turn_chat": True, "seed": 7}
    lengths = {"system_prompt_len": 12, "question_len": 6, "output_len": 8}
    stage = {"num_requests": SESSIONS * TURNS, "concurrency_level": SESSIONS}
    async with FakeResponsesServer() as server:
        config = {
            "api": {"type": "responses", "streaming": True, "responses": {"stateful": stateful}},
            "data": {"type": "shared_prefix", "shared_prefix": {**sessions, **lengths}},
            "load": {"type": "concurrent", "stages": [stage], "num_workers": 2},
            "server": {"type": "vllm", "model_name": "fake-model", "base_url": server.base_url},
            "tokenizer": {"pretrained_model_name_or_path": str(extract_tarball(TOKENIZER_TARBALL))},
            "report": {"request_lifecycle": {"summary": True, "per_request": True}},
        }
        result = await run_benchmark_minimal(config, timeout_sec=120)
    return server.served, assert_successful_run(result, SESSIONS * TURNS)


# The same 12 turns, resent and chained -> the server reads the same 12 conversations: 4 of 1 message, 4 of 3 and 4 of 5.
# Resending, each request holds its whole conversation, with store false and no previous_response_id. Chaining, it holds
# one message, with store true, and names a response from the second turn on. The report has rounds 1 to 3 of each
# session and the input tokens the server counted.
@pytest.mark.asyncio
async def test_resent_and_chained_sessions_are_the_same_conversations() -> None:
    read = {}
    for stateful in (False, True):
        served, entries = await _run(stateful)
        read[stateful] = sorted(request.conversation for request in served)
        assert Counter(map(len, read[stateful])) == {1: SESSIONS, 3: SESSIONS, 5: SESSIONS}
        for sent, options, conversation in served:
            assert options["store"] is stateful
            assert len(sent) == (1 if stateful else len(conversation))
            assert ("previous_response_id" in options) is (stateful and len(conversation) > 1)

        infos = [entry["info"] for entry in entries]
        assert Counter(info["extra_info"]["chat_round"] for info in infos) == {1: SESSIONS, 2: SESSIONS, 3: SESSIONS}
        assert len({info["extra_info"]["user_session"] for info in infos}) == SESSIONS
        counted = sorted(sum(len(text.split()) for _, text in conversation) for conversation in read[stateful])
        assert sorted(info["request_metrics"]["text"]["input_tokens"] for info in infos) == counted
    assert read[True] == read[False]
