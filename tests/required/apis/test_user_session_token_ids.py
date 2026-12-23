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
"""Unit tests for multi-turn sessions kept in token ids on vLLM's /inference/v1/generate (#649)."""

import asyncio
import json
from typing import AsyncGenerator, Callable, Iterator, List, Optional, Tuple
from unittest.mock import AsyncMock, MagicMock

import pytest

from inference_perf.apis import InferenceInfo
from inference_perf.apis.user_session import LocalTokenIdUserSession, LocalUserSession, UserSessionVLLMGenerateAPIData
from inference_perf.config import APIConfig, APIType
from inference_perf.payloads import RequestBody, RequestMetrics, Text

PREFIX = [1, 2, 3]
UNARY = APIConfig(type=APIType.VLLMGenerate, streaming=False)
STREAMING = APIConfig(type=APIType.VLLMGenerate, streaming=True)


# Empties the process-wide session registry before and after each test.
@pytest.fixture(autouse=True)
def _clear_sessions() -> Iterator[None]:
    LocalUserSession.clear_instances()
    yield
    LocalUserSession.clear_instances()


# Registers session "s": prefix [1, 2, 3], context limited to `max_model_len` tokens (None: no limit).
def _session(max_model_len: Optional[int] = None) -> LocalTokenIdUserSession:
    session = LocalTokenIdUserSession("s", PREFIX, max_model_len)
    LocalUserSession._instances["s"] = session
    return session


# A turn of session "s" whose own ids are `own`, asking for `max_tokens` (0: the client's).
def _turn(own: List[int], max_tokens: int = 4) -> UserSessionVLLMGenerateAPIData:
    return UserSessionVLLMGenerateAPIData(token_ids=own, max_tokens=max_tokens, user_session_id="s", target_round=0)


# A unary response that generated `ids`, with no usage.
def _unary(ids: List[int]) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value={"choices": [{"index": 0, "token_ids": ids, "finish_reason": "length"}]})
    return response


# A streamed response that generated `ids`, one per chunk, then [DONE].
def _streamed(ids: List[int]) -> MagicMock:
    frames = [{"choices": [{"index": 0, "token_ids": [token_id], "finish_reason": None}]} for token_id in ids]
    chunks = [b"data: " + json.dumps(frame).encode() + b"\n\n" for frame in frames] + [b"data: [DONE]\n\n"]

    async def iter_any() -> AsyncGenerator[bytes, None]:
        for chunk in chunks:
            yield chunk

    response = MagicMock()
    response.content.iter_any = iter_any
    return response


# Builds `turn` with the client's `client_max_tokens`, failing once it has waited `timeout` seconds for the
# session's turn; returns the request body.
async def _build(turn: UserSessionVLLMGenerateAPIData, client_max_tokens: int = 8, timeout: float = 1) -> RequestBody:
    return await asyncio.wait_for(turn.to_request_body("m", client_max_tokens, ignore_eos=False, streaming=False), timeout)


# The token ids `turn` sends, built as _build builds it.
async def _sent(turn: UserSessionVLLMGenerateAPIData, client_max_tokens: int = 8, timeout: float = 1) -> List[int]:
    return list((await _build(turn, client_max_tokens, timeout))["token_ids"])


# Builds `turn` with the client's 8 max tokens and answers it with `response`; returns the ids sent and the info.
async def _send(
    turn: UserSessionVLLMGenerateAPIData, config: APIConfig, response: MagicMock
) -> Tuple[List[int], InferenceInfo]:
    body = await asyncio.wait_for(turn.to_request_body("m", 8, ignore_eos=False, streaming=config.streaming), 1)
    info = await turn.process_response(response, config, MagicMock())
    return list(body["token_ids"]), info


# Prefix [1, 2, 3]. Turn 1 sends its own [4, 5] and gets [6, 7]; turn 2 sends its own [8] and gets [9]; turn 3's
# own ids are [10] -> turn 2 sends turn 1's ids, then [6, 7], then [8]; turn 3 sends turn 2's ids, then [9],
# then [10]. Unary and streamed.
@pytest.mark.parametrize(("config", "respond"), [(UNARY, _unary), (STREAMING, _streamed)], ids=["unary", "streamed"])
async def test_turn_n_plus_1_sends_turn_n_ids_then_the_generated_ids(
    config: APIConfig, respond: Callable[[List[int]], MagicMock]
) -> None:
    _session()

    first, _ = await _send(_turn([4, 5]), config, respond([6, 7]))
    second, _ = await _send(_turn([8]), config, respond([9]))
    third, _ = await _send(_turn([10]), config, respond([11]))

    assert first == [1, 2, 3, 4, 5]
    assert second == first + [6, 7] + [8]
    assert third == second + [9] + [10]


# A turn with 0 max tokens, built for model "my-model" with the client's 16 max tokens, ignore_eos and streaming ->
# the body names "my-model", sends [1, 2, 3, 8], and asks for the client's 16 tokens with ignore_eos and
# detokenize off, streamed with usage.
async def test_the_request_body_carries_the_clients_settings() -> None:
    _session()

    body = await asyncio.wait_for(_turn([8], max_tokens=0).to_request_body("my-model", 16, ignore_eos=True, streaming=True), 1)

    assert body == {
        "model": "my-model",
        "token_ids": [1, 2, 3, 8],
        "sampling_params": {"max_tokens": 16, "ignore_eos": True, "detokenize": False},
        "stream": True,
        "stream_options": {"include_usage": True},
    }


# A turn answered for LoRA adapter "adapter-a" -> its info names the adapter.
async def test_the_info_names_the_lora_adapter() -> None:
    _session()
    turn = _turn([8])
    await _build(turn)

    info = await turn.process_response(_unary([9]), UNARY, MagicMock(), "adapter-a")

    assert info.lora_adapter == "adapter-a"


# Two answered turns of session "s" -> their infos name session "s" and rounds 1 and 2, and the input tokens are
# the ids sent (5, then 8), since the response has no usage.
async def test_each_turn_reports_its_session_round_and_the_ids_sent() -> None:
    _session()

    _, first = await _send(_turn([4, 5]), UNARY, _unary([6, 7]))
    _, second = await _send(_turn([8]), UNARY, _unary([9]))

    assert first.extra_info == {"user_session": "s", "chat_round": 1}
    assert second.extra_info == {"user_session": "s", "chat_round": 2}
    assert first.request_metrics.text.input_tokens == 5
    assert second.request_metrics.text.input_tokens == 8


# Turn 1 ([4, 5]) is sent and fails with no response -> its info names session "s", round 1, and 0 input tokens,
# and turn 2 ([8]) sends [1, 2, 3, 8]: the failed turn adds nothing.
async def test_a_failed_turn_leaves_the_conversation_as_it_was() -> None:
    _session()
    failed = _turn([4, 5])
    await _build(failed)

    info = await failed.process_failure(None, UNARY, None, RuntimeError("connection reset"))

    assert info is not None
    assert info.extra_info == {"user_session": "s", "chat_round": 1}
    assert info.request_metrics.text.input_tokens == 0
    assert await _sent(_turn([8])) == [1, 2, 3, 8]


# A turn that fails before its request is built holds no turn -> its info reads the registered session's round, 0,
# and the session's next turn is not held up.
async def test_a_turn_that_fails_before_it_is_built_reports_the_session_round() -> None:
    _session()

    info = await _turn([4, 5]).process_failure(None, UNARY, None, RuntimeError("cancelled"))

    assert info is not None
    assert info.extra_info == {"user_session": "s", "chat_round": 0}
    assert await _sent(_turn([8])) == [1, 2, 3, 8]


# Turn 1 ([4, 5]) is built, then its task ends with no response -> turn 2 is not left waiting for the session and
# sends [1, 2, 3, 8].
async def test_a_turn_cancelled_in_flight_gives_the_turn_back_unchanged() -> None:
    _session()
    cancelled = _turn([4, 5])
    await _build(cancelled)

    cancelled.on_request_finished()

    assert await _sent(_turn([8])) == [1, 2, 3, 8]


# The mock client completes turn 1 ([4, 5]) with no response -> its info names session "s", round 1, and turn 2
# ([8]) sends [1, 2, 3, 4, 5, 8]: the turn's own ids stay, with no generated ids after them.
async def test_a_mock_completion_keeps_the_turn_with_no_generated_ids() -> None:
    _session()
    first = _turn([4, 5])
    await _build(first)
    info = InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=5)))

    first.on_completion(info)

    assert info.extra_info == {"user_session": "s", "chat_round": 1}
    assert await _sent(_turn([8])) == [1, 2, 3, 4, 5, 8]


# Turn 1 is answered, turn 2 is built and holds the session, then the worker ends turn 1's task -> turn 1 has
# ended its turn already, so turn 3 still waits for turn 2.
async def test_a_turn_ends_once() -> None:
    _session()
    first = _turn([4, 5])
    await _send(first, UNARY, _unary([6, 7]))
    await _build(_turn([8]))

    first.on_request_finished()

    with pytest.raises(asyncio.TimeoutError):
        await _sent(_turn([9]), timeout=0.05)


# Turn 1 takes session "s" (round 1); a new stage then registers a new session under "s"; turn 1's response
# arrives -> it reports round 1 and ends on the session it took: the new session has no turns.
async def test_a_turn_ends_on_the_session_it_took() -> None:
    old = _session()
    first = _turn([4, 5])
    await _build(first)
    LocalUserSession.clear_instances()
    new = _session()

    info = await first.process_response(_unary([6, 7]), UNARY, MagicMock())

    assert info.extra_info == {"user_session": "s", "chat_round": 1}
    assert old.turn_ids == [[4, 5, 6, 7]]
    assert new.turn_ids == []


# max_model_len 10, 12 or 13 and 4 max tokens (the request's 4, or the client's 4 when the request has 0) leave 6, 8
# or 9 ids. Finished turns [4, 5] and [6, 7]; turn 3's own ids are [8, 9]. 3 + 2 + 2 + 2 = 9 ids: they fit 9, so all
# go; they do not fit 8, so turn 3 sends [1, 2, 3, 6, 7, 8, 9]; with 6, both turns stay out. The turns left out leave
# the session when turn 3 completes with [10], not before.
@pytest.mark.parametrize(
    ("max_model_len", "request_max_tokens", "client_max_tokens", "expected", "kept"),
    [
        (13, 4, 8, [1, 2, 3, 4, 5, 6, 7, 8, 9], [[4, 5], [6, 7]]),
        (12, 4, 8, [1, 2, 3, 6, 7, 8, 9], [[6, 7]]),
        (12, 0, 4, [1, 2, 3, 6, 7, 8, 9], [[6, 7]]),
        (10, 4, 8, [1, 2, 3, 8, 9], []),
    ],
    ids=["fits", "oldest-turn-dropped", "client-max-tokens", "both-turns-dropped"],
)
async def test_the_oldest_turns_go_when_the_prompt_does_not_fit(
    max_model_len: int, request_max_tokens: int, client_max_tokens: int, expected: List[int], kept: List[List[int]]
) -> None:
    session = _session(max_model_len)
    session.turn_ids = [[4, 5], [6, 7]]
    turn = _turn([8, 9], max_tokens=request_max_tokens)

    sent = await _sent(turn, client_max_tokens)

    assert sent == expected
    assert session.turn_ids == [[4, 5], [6, 7]]

    await turn.process_response(_unary([10]), UNARY, MagicMock())

    assert session.turn_ids == kept + [[8, 9, 10]]


# The same session with room for 8 ids. Turn 3 ([8, 9]) leaves the oldest turn out and then fails, or is cancelled
# -> the session keeps both turns, and turn 4 ([8]), which fits with them, sends [1, 2, 3, 4, 5, 6, 7, 8].
@pytest.mark.parametrize("cancelled", [False, True], ids=["failed", "cancelled"])
async def test_a_turn_that_does_not_complete_drops_no_turn(cancelled: bool) -> None:
    session = _session(12)
    session.turn_ids = [[4, 5], [6, 7]]
    lost = _turn([8, 9])
    assert await _sent(lost) == [1, 2, 3, 6, 7, 8, 9]

    if cancelled:
        lost.on_request_finished()
    else:
        await lost.process_failure(None, UNARY, None, RuntimeError("connection reset"))

    assert session.turn_ids == [[4, 5], [6, 7]]
    assert await _sent(_turn([8])) == [1, 2, 3, 4, 5, 6, 7, 8]


# max_model_len 6 and 4 max tokens leave 2 ids, fewer than the prefix [1, 2, 3] and the own ids [8] -> the finished
# turn is left out and the request is sent as [1, 2, 3, 8], with nothing cut, for the server to refuse.
async def test_a_prefix_and_turn_that_do_not_fit_go_uncut() -> None:
    session = _session(6)
    session.turn_ids = [[4, 5]]

    assert await _sent(_turn([8])) == [1, 2, 3, 8]
    assert session.turn_ids == [[4, 5]]


# No max_model_len and 4 max tokens -> nothing is dropped, however long the conversation: 3 + 2 * 50 + 1 ids go.
async def test_with_no_max_model_len_nothing_is_dropped() -> None:
    session = _session()
    session.turn_ids = [[4, 5]] * 50

    sent = await _sent(_turn([8]))

    assert len(sent) == 104
    assert len(session.turn_ids) == 50


# No session "s" registered -> the turn sends only its own ids [8], and a token-id session "s" with no prefix is
# registered for the turns after it.
async def test_a_session_that_was_not_primed_starts_with_no_prefix() -> None:
    assert await _sent(_turn([8])) == [8]

    session = LocalUserSession._instances["s"]
    assert isinstance(session, LocalTokenIdUserSession)
    assert session.user_session_id == "s"
    assert session.prefix_ids == []


# A text session registered as "s" -> a token-id turn of "s" replaces it with a token-id session and sends [8].
async def test_a_text_session_under_the_id_is_replaced() -> None:
    LocalUserSession._instances["s"] = LocalUserSession("s", context="text")

    assert await _sent(_turn([8])) == [8]
    assert isinstance(LocalUserSession._instances["s"], LocalTokenIdUserSession)


# A session built from the list [1, 2] with max_model_len 10, then 3 appended to that list -> the session's prefix
# is still [1, 2], it has no turns, and its limit is 10.
def test_a_session_copies_its_prefix_and_starts_with_no_turns() -> None:
    prefix = [1, 2]
    session = LocalTokenIdUserSession("s", prefix, 10)
    prefix.append(3)

    assert session.prefix_ids == [1, 2]
    assert session.turn_ids == []
    assert session.max_model_len == 10
