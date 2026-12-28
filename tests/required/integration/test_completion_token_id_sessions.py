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
"""Multi-turn sessions kept in token ids on /v1/completions (#649), through the real client over HTTP.

The fake server answers as vLLM's completions stream does: a request that sets ``return_token_ids`` gets the ids of
each chunk's tokens as ``token_ids``, and the end token's id comes with no text.
"""

import json
from contextlib import asynccontextmanager
from typing import AsyncIterator, Dict, Iterator, List

import pytest
from aiohttp import web
from openai_client_harness import run_request_against

from inference_perf.apis import RequestLifecycleMetric
from inference_perf.apis.completion_token_ids import UserSessionTokenIdCompletionAPIData
from inference_perf.apis.user_session import LocalTokenIdUserSession, LocalUserSession
from inference_perf.config import APIConfig, APIType

API = APIConfig(type=APIType.Completion, streaming=True, return_token_ids=True)
END_ID = 99


# Empties the process-wide session registry before and after each test.
@pytest.fixture(autouse=True)
def _clear_sessions() -> Iterator[None]:
    LocalUserSession.clear_instances()
    yield
    LocalUserSession.clear_instances()


# Serves /v1/completions and yields its base URL. Every reply generates two tokens, one chunk each: id 50 + the number
# of requests so far with the text "x", then END_ID with no text. `bodies` collects the request bodies. A server that
# does not know return_token_ids (`knows_option` False) sends the same chunks without the ids.
@asynccontextmanager
async def _server(bodies: List[Dict[str, object]], knows_option: bool = True) -> AsyncIterator[str]:
    async def handle(request: web.Request) -> web.StreamResponse:
        bodies.append(await request.json())
        with_ids = knows_option and bodies[-1].get("return_token_ids") is True
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for token_id, text, reason in ((50 + len(bodies), "x", None), (END_ID, "", "stop")):
            choice = {"index": 0, "text": text, "finish_reason": reason, **({"token_ids": [token_id]} if with_ids else {})}
            await response.write(f"data: {json.dumps({'choices': [choice]})}\n\n".encode())
        usage = {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}
        await response.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
        return response

    app = web.Application()
    app.router.add_post("/v1/completions", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    try:
        yield f"http://127.0.0.1:{runner.addresses[0][1]}"
    finally:
        await runner.cleanup()


# Registers session "s": prefix ids [1, 2, 3], a context of `max_model_len` tokens.
def _session(max_model_len: int = 1000) -> None:
    LocalUserSession._instances["s"] = LocalTokenIdUserSession("s", [1, 2, 3], max_model_len)


# Sends one turn of session "s" with the ids `own`, asking for 4 tokens, and returns the metric recorded for it.
async def _send(url: str, own: List[int]) -> RequestLifecycleMetric:
    turn = UserSessionTokenIdCompletionAPIData(token_ids=own, max_tokens=4, user_session_id="s", target_round=0)
    return await run_request_against(url, API, turn, ignore_eos=False)


# Turn 1 sends [1, 2, 3] + [4, 5] and gets [51, 99]; turn 2's own id is 6, turn 3's is 7 -> each prompt is the one
# before it, the ids returned for it (the end token's too), then its own. The body is a completion's, asks for the
# ids, and has no text. Every turn reports its 2 ids as the output, although only one has text.
async def test_each_turn_sends_the_prompt_before_it_then_the_ids_returned() -> None:
    _session()
    bodies: List[Dict[str, object]] = []

    async with _server(bodies) as url:
        metrics = [await _send(url, own) for own in ([4, 5], [6], [7])]

    first = [1, 2, 3, 4, 5]
    second = first + [51, END_ID] + [6]
    assert [body["prompt"] for body in bodies] == [first, second, second + [52, END_ID] + [7]]
    assert {key: value for key, value in bodies[0].items() if key != "prompt"} == {
        "model": "fake-model",
        "max_tokens": 4,
        "ignore_eos": False,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    for round_, metric in enumerate(metrics, start=1):
        assert metric.error is None
        assert metric.info.extra_info == {"user_session": "s", "chat_round": round_}
        assert metric.info.response_metrics is not None and metric.info.response_metrics.output_tokens == 2
        assert (metric.max_tokens, metric.ignore_eos) == (4, False)


# The server ignores return_token_ids: turn 1 ([4, 5]) gets text and a usage of 2 completion tokens, but no ids -> the
# turn fails as TokenIdsMissingError, and turn 2 ([6]) sends [1, 2, 3, 6]: no text and no lost turn in between.
async def test_a_reply_without_ids_fails_the_turn_and_leaves_the_session_as_it_was() -> None:
    _session()
    bodies: List[Dict[str, object]] = []

    async with _server(bodies, knows_option=False) as url:
        failed = await _send(url, [4, 5])
        await _send(url, [6])

    assert failed.error is not None and failed.error.error_type == "TokenIdsMissingError"
    assert bodies[1]["prompt"] == [1, 2, 3, 6]


# A 13-token context less the 4 tokens asked for leaves 9 ids. Turn 1 sends 5 ids and adds 2, turn 2 sends 8. Turn 3
# would send 11, so the oldest turn, [4, 5, 51, 99], is left out: the prefix, turn 2's [6, 52, 99], then [7].
async def test_the_oldest_turn_is_left_out_when_the_prompt_does_not_fit() -> None:
    _session(max_model_len=13)
    bodies: List[Dict[str, object]] = []

    async with _server(bodies) as url:
        for own in ([4, 5], [6], [7]):
            await _send(url, own)

    assert bodies[2]["prompt"] == [1, 2, 3, 6, 52, END_ID, 7]


# A turn with no max_tokens of its own, not streamed -> a completion that asks for the client's 16 tokens, with no
# stream_options.
async def test_a_turn_without_max_tokens_asks_for_the_clients() -> None:
    _session()
    turn = UserSessionTokenIdCompletionAPIData(token_ids=[4], user_session_id="s", target_round=0)

    body = await turn.to_request_body("m", 16, ignore_eos=True, streaming=False)

    assert turn.get_api_type() is APIType.Completion
    assert body == {"model": "m", "prompt": [1, 2, 3, 4], "max_tokens": 16, "ignore_eos": True, "stream": False}
