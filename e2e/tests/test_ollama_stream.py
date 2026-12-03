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
"""api.type ollama_generate and ollama_chat from config to report, against a fake Ollama (#1000).

llm-d-inference-sim does not serve Ollama's /api routes, so inference-perf runs
against ``FakeOllamaServer`` (``tests/required/integration/fake_ollama_server.py``),
which streams newline-delimited JSON the way Ollama does: one line per token,
then a done line with prompt_eval_count and eval_count. The server stamps when
each request arrived and when each line was sent.

A correct run reports N output tokens per request, matching the server's
eval_count, no token count mismatch, and TTFT and TPOT that agree with the
server's stamps. Read as SSE, the stream has no data frames and every request
fails as empty.
"""

import statistics
import sys
from pathlib import Path
from typing import Any, List

import pytest
from transformers import AutoTokenizer

from utils.accuracy import (
    SUMMARY_REPORT,
    assert_successful_run,
    client_output_tokens,
    request_body,
    server_completion_tokens,
)
from utils.benchmark import run_benchmark_minimal
from utils.testdata import extract_tarball

# The fake server lives with the integration tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "required" / "integration"))
from fake_ollama_server import MODEL, FakeOllamaServer  # noqa: E402

TOKENIZER_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"
CORPUS = "The quick brown fox jumps over the lazy dog while the farmer counts his sheep before dawn."
N_TOKENS = 16
TOKEN_DELAY = 0.02
RATE = 2
DURATION = 3
N_REQUESTS = RATE * DURATION

# How far a reported mean may sit from the server's, in seconds (as in
# test_sglang_generate_stream.py).
FIRST_TOKEN_TOLERANCE = 0.06
PER_TOKEN_TOLERANCE = 0.008

pytestmark = pytest.mark.xdist_group(name="ollama")


# The first n tokens of `corpus` as n strings of one token each, cut at the
# tokenizer's own offsets. Fails if a piece does not re-encode to one token.
def _one_token_chunks(tokenizer: Any, corpus: str, n: int) -> List[str]:
    offsets = tokenizer(corpus, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    assert len(offsets) >= n, f"corpus has {len(offsets)} tokens, need {n}"
    starts = [offset[0] for offset in offsets[:n]] + [offsets[n - 1][1]]
    chunks = [corpus[a:b] for a, b in zip(starts[:-1], starts[1:], strict=True)]

    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False).input_ids)

    assert count("".join(chunks)) == n and all(count(chunk) == 1 for chunk in chunks), chunks
    return chunks


# 6 streamed requests of 16 one-token lines, 20 ms apart, on each route -> 16 output tokens per request
# (client and server), no mismatch, TTFT, TPOT and ITL reported, TTFT and TPOT within tolerance of the
# server's stamps, and the model name auto-detected from /v1/models.
@pytest.mark.asyncio
@pytest.mark.parametrize("api_type, route", [("ollama_generate", "/api/generate"), ("ollama_chat", "/api/chat")])
async def test_ollama_stream_from_config_to_report(api_type: str, route: str) -> None:
    tokenizer_path = str(extract_tarball(TOKENIZER_TARBALL))
    tokens = _one_token_chunks(AutoTokenizer.from_pretrained(tokenizer_path), CORPUS, N_TOKENS)

    async with FakeOllamaServer(tokens, delay=TOKEN_DELAY) as server:
        result = await run_benchmark_minimal(
            {
                "data": {"type": "mock"},
                "load": {"type": "constant", "stages": [{"rate": RATE, "duration": DURATION}], "num_workers": 1},
                "api": {"type": api_type, "streaming": True},
                "server": {"type": "ollama", "base_url": server.base_url},
                "tokenizer": {"pretrained_model_name_or_path": tokenizer_path},
                "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
            },
            timeout_sec=120,
        )

    entries = assert_successful_run(result, N_REQUESTS)
    assert [client_output_tokens(entry) for entry in entries] == [N_TOKENS] * N_REQUESTS
    assert [server_completion_tokens(entry) for entry in entries] == [N_TOKENS] * N_REQUESTS
    assert all(request_body(entry)["model"] == MODEL for entry in entries)

    assert len(server.served) == N_REQUESTS
    assert all(r.route == route and r.body.get("stream") is True for r in server.served)

    assert result.reports is not None
    summary = result.reports[SUMMARY_REPORT]["successes"]
    assert summary["token_count_mismatches"] == 0
    latency = summary["latency"]
    assert latency["inter_token_latency"] is not None

    expected_ttft = statistics.mean(r.send_times[0] - r.arrival_time for r in server.served)
    expected_per_token = statistics.mean((r.send_times[-1] - r.send_times[0]) / (N_TOKENS - 1) for r in server.served)
    assert latency["time_to_first_token"]["mean"] == pytest.approx(expected_ttft, abs=FIRST_TOKEN_TOLERANCE)
    assert latency["time_per_output_token"]["mean"] == pytest.approx(expected_per_token, abs=PER_TOKEN_TOLERANCE)
