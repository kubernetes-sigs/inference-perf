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
"""api.type tgi_generate from config to report, streamed and unary, against a fake TGI (#996).

llm-d-inference-sim does not serve TGI's native routes, so inference-perf runs
against ``FakeTGIServer`` (``tests/required/integration/fake_tgi_server.py``),
which answers in the shapes TGI's router writes: /generate_stream sends one
SSE event per token with ``details`` on the last, /generate returns the text,
``details`` and the ``x-prompt-tokens`` header. The server stamps when each
request arrived and when each event was sent.

A correct run sends ``inputs`` and ``parameters`` (``max_new_tokens``,
``details: true``) with no ``model`` to the route for its mode, reports N output
tokens per request, matching ``details.generated_tokens`` (the fake stops at
``length``, so there is no EOS), no token count mismatch on the stream, and TTFT
and TPOT that agree with the server's stamps.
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
    response_metrics,
    server_completion_tokens,
)
from utils.benchmark import run_benchmark_minimal
from utils.testdata import extract_tarball

# The fake server lives with the integration tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "required" / "integration"))
from fake_tgi_server import FakeTGIServer  # noqa: E402

TOKENIZER_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"
CORPUS = "The quick brown fox jumps over the lazy dog while the farmer counts his sheep before dawn."
N_TOKENS = 16
PROMPT_TOKENS = 4
TOKEN_DELAY = 0.02
RATE = 2
DURATION = 3
N_REQUESTS = RATE * DURATION

# How far a reported mean may sit from the server's, in seconds (as in
# test_ollama_stream.py).
FIRST_TOKEN_TOLERANCE = 0.06
PER_TOKEN_TOLERANCE = 0.008

pytestmark = pytest.mark.xdist_group(name="tgi")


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


# 6 requests of 16 one-token events, 20 ms apart, streamed and unary, with server.type tgi -> each on its
# route with inputs + parameters (max_new_tokens, details) and no model; 16 output tokens per request,
# matching details.generated_tokens, and the server's 4 prompt tokens. Streamed: no token count mismatch,
# TTFT, TPOT and ITL reported, TTFT and TPOT within tolerance of the server's stamps.
@pytest.mark.asyncio
@pytest.mark.parametrize("streaming, route", [(True, "/generate_stream"), (False, "/generate")])
async def test_tgi_generate_from_config_to_report(streaming: bool, route: str) -> None:
    tokenizer_path = str(extract_tarball(TOKENIZER_TARBALL))
    tokens = _one_token_chunks(AutoTokenizer.from_pretrained(tokenizer_path), CORPUS, N_TOKENS)

    async with FakeTGIServer(tokens, delay=TOKEN_DELAY, prompt_tokens=PROMPT_TOKENS) as server:
        result = await run_benchmark_minimal(
            {
                "data": {"type": "mock"},
                "load": {"type": "constant", "stages": [{"rate": RATE, "duration": DURATION}], "num_workers": 1},
                "api": {"type": "tgi_generate", "streaming": streaming},
                "server": {"type": "tgi", "base_url": server.base_url, "ignore_eos": False},
                "tokenizer": {"pretrained_model_name_or_path": tokenizer_path},
                "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
            },
            timeout_sec=120,
        )

    entries = assert_successful_run(result, N_REQUESTS)
    assert [client_output_tokens(entry) for entry in entries] == [N_TOKENS] * N_REQUESTS
    assert [server_completion_tokens(entry) for entry in entries] == [N_TOKENS] * N_REQUESTS
    assert all(response_metrics(entry)["server_usage"]["prompt_tokens"] == PROMPT_TOKENS for entry in entries)

    assert len(server.served) == N_REQUESTS
    for served in server.served:
        assert served.route == route
        assert "model" not in served.body
        parameters = served.body["parameters"]
        assert isinstance(parameters, dict) and parameters["details"] is True
        assert isinstance(parameters["max_new_tokens"], int) and parameters["max_new_tokens"] > 0
    assert all(request_body(entry)["inputs"] for entry in entries)

    assert result.reports is not None
    summary = result.reports[SUMMARY_REPORT]["successes"]
    if not streaming:
        return

    assert summary["token_count_mismatches"] == 0
    assert summary["requests_with_token_ids"] == N_REQUESTS
    latency = summary["latency"]
    assert latency["inter_token_latency"] is not None

    expected_ttft = statistics.mean(r.send_times[0] - r.arrival_time for r in server.served)
    expected_per_token = statistics.mean((r.send_times[-1] - r.send_times[0]) / (N_TOKENS - 1) for r in server.served)
    assert latency["time_to_first_token"]["mean"] == pytest.approx(expected_ttft, abs=FIRST_TOKEN_TOLERANCE)
    assert latency["time_per_output_token"]["mean"] == pytest.approx(expected_per_token, abs=PER_TOKEN_TOLERANCE)
