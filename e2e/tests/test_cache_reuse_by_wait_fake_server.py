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
"""End to end: cache reuse by the wait before a turn, from synthetic agent sessions to the report.

The server below forgets a conversation one second after its last request, the way a
busy server evicts the KV blocks of an agent that waits for a tool. A run whose
sessions wait 0.2 s or 2 s has to show that in the report.
"""

import time
from typing import List, Tuple

import pytest
from aiohttp import web

from utils.accuracy import SUMMARY_REPORT, assert_successful_run
from utils.benchmark import run_benchmark_minimal
from utils.testdata import extract_tarball

TOKENIZER_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"
CACHE_TTL = 1.0
SESSIONS, TURNS = 6, 4

pytestmark = pytest.mark.xdist_group(name="cache_reuse")


class ForgetfulServer:
    """Answers chat completions, one token per word, and reports the longest known prefix of the last CACHE_TTL seconds as cached."""

    def __init__(self) -> None:
        self.known: List[Tuple[float, str]] = []

    async def health(self, request: web.Request) -> web.Response:
        return web.Response()

    async def chat(self, request: web.Request) -> web.Response:
        messages = (await request.json())["messages"]
        prompt = " ".join(f"<{message['role']}> {message['content']}" for message in messages)
        now = time.monotonic()
        cached = max((len(p.split()) for t, p in self.known if now - t < CACHE_TTL and prompt.startswith(p)), default=0)
        answer = f"answer {len(self.known)}"
        self.known.append((now, f"{prompt} <assistant> {answer}"))
        usage = {
            "prompt_tokens": len(prompt.split()),
            "completion_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
        message = {"role": "assistant", "content": answer}
        return web.json_response({"choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": usage})


# 6 sessions of 4 turns that wait 0.2 or 2 s before a turn, on a server that forgets after 1 s -> every pair of turns is
# counted; after the short waits all of the previous turn is still cached, after the long ones nothing.
@pytest.mark.asyncio
async def test_the_report_shows_what_a_wait_costs() -> None:
    app = web.Application()
    server = ForgetfulServer()
    app.router.add_get("/health", server.health)
    app.router.add_post("/v1/chat/completions", server.chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        result = await run_benchmark_minimal(
            {
                "data": {
                    "type": "synthetic_agentic",
                    "synthetic_agentic": {
                        "num_sessions": SESSIONS,
                        "seed": 1,
                        "theme_mix": {"generic": {"weight": 1.0}},
                        "turns_per_session": {"type": "fixed", "mean": TURNS},
                        "fanout_probability": 0.0,
                        "tool_loop_depth": {"type": "fixed", "mean": 0},
                        "tool_catalog_size_per_agent": {"type": "fixed", "mean": 0},
                        "input_tokens_per_turn": {"type": "fixed", "mean": 50},
                        "output_tokens_per_turn": {"type": "fixed", "mean": 10},
                        "user_think_time_sec": "0.2 + 1.8 * Binomial(1, 0.5)",
                    },
                },
                "load": {"type": "trace_session_replay", "stages": [{"concurrent_sessions": SESSIONS}], "num_workers": 1},
                "api": {"type": "chat", "streaming": False},
                "server": {"type": "vllm", "base_url": f"http://127.0.0.1:{runner.addresses[0][1]}", "model_name": "fake"},
                "tokenizer": {"pretrained_model_name_or_path": str(extract_tarball(TOKENIZER_TARBALL))},
                "report": {"request_lifecycle": {"summary": True, "per_request": True}},
            },
            timeout_sec=120,
        )
    finally:
        await runner.cleanup()

    assert_successful_run(result, SESSIONS * TURNS)
    assert result.reports is not None
    reuse = result.reports[SUMMARY_REPORT]["successes"]["cache_reuse_by_wait"]
    assert sum(group["requests"] for group in reuse.values()) == SESSIONS * (TURNS - 1)
    assert set(reuse) == {"<1s", "1-5s"}
    assert reuse["<1s"]["reused_percent"] == 100
    assert reuse["1-5s"]["reused_percent"] == 0
