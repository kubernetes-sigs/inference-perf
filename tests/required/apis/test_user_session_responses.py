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
"""Unit tests for the turns of a /v1/responses session (#765): who holds the session, and how long its conversation is."""

import asyncio
import json
from typing import AsyncGenerator, Dict, Iterator, List, Optional, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from inference_perf.apis import ChatMessage, InferenceInfo
from inference_perf.apis.response_errors import InvalidResponseError
from inference_perf.apis.user_session import LocalResponsesUserSession, LocalUserSession, UserSessionResponsesAPIData
from inference_perf.config import APIConfig, APIType
from inference_perf.payloads import RequestMetrics, Text

UNARY = APIConfig(type=APIType.Responses, streaming=False)
STREAMING = APIConfig(type=APIType.Responses, streaming=True)
WORDS = MagicMock(count_tokens=lambda text, **_: len(text.split()))
# What a turn sends: its input texts and the response it chains on.
Sent = Tuple[List[str], Optional[str]]


# Empties the process-wide session registry before and after each test.
@pytest.fixture(autouse=True)
def _clear_sessions() -> Iterator[None]:
    LocalUserSession.clear_instances()
    yield
    LocalUserSession.clear_instances()


# Registers session "s", with the prefix "p " and words as tokens, within `max_model_len` tokens (None: no limit).
def _session(max_model_len: Optional[int] = None, tokenizer: Optional[MagicMock] = WORDS) -> LocalResponsesUserSession:
    session = LocalResponsesUserSession("s", system_prompt="p ", tokenizer=tokenizer, max_model_len=max_model_len)
    LocalUserSession._instances["s"] = session
    return session


# A turn of session "s" that says "hi" and asks for `max_tokens` (0: the client's).
def _turn(stateful: bool = True, max_tokens: int = 4) -> UserSessionResponsesAPIData:
    hi = ChatMessage(role="user", content="hi")
    return UserSessionResponsesAPIData(
        messages=[hi], max_tokens=max_tokens, user_session_id="s", target_round=0, stateful=stateful
    )


# Builds `turn` with the client's `client_max_tokens`, failing once it has waited `timeout` seconds for the session.
async def _send(turn: UserSessionResponsesAPIData, client_max_tokens: int = 8, timeout: float = 1) -> Sent:
    body = await asyncio.wait_for(turn.to_request_body("m", client_max_tokens, ignore_eos=False, streaming=False), timeout)
    return [item["content"] for item in body["input"]], body.get("previous_response_id")


# Answers `turn` with the text "ok", the id `response_id` and `usage`, in one body or streamed.
async def _answer(
    turn: UserSessionResponsesAPIData,
    response_id: str = "r1",
    usage: Optional[Dict[str, object]] = None,
    streaming: bool = False,
) -> InferenceInfo:
    output = [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]
    done = {"id": response_id, "status": "completed", "output": output, "usage": usage or {"input_tokens": 2}}
    events = [{"type": "response.output_text.delta", "delta": "ok"}, {"type": "response.completed", "response": done}]

    async def iter_any() -> AsyncGenerator[bytes, None]:
        for event in events:
            yield b"data: " + json.dumps(event).encode() + b"\n\n"

    response = MagicMock(json=AsyncMock(return_value=done))
    response.content.iter_any = iter_any
    return await turn.process_response(response, STREAMING if streaming else UNARY, WORDS, "adapter")


# A stateful turn for 0 tokens, built with the client's model, 16 max tokens, ignore_eos and streaming -> the whole body.
async def test_the_body_carries_the_clients_settings() -> None:
    _session()
    body = await _turn(max_tokens=0).to_request_body("m1", 16, ignore_eos=True, streaming=True)
    message = {"type": "message", "role": "user", "content": "p hi"}
    limits = {"max_output_tokens": 16, "ignore_eos": True}
    assert body == {"model": "m1", "input": [message], **limits, "stream": True, "store": True}


# Turn 2 is sent while turn 1 is in flight -> it waits, and goes out chained on turn 1's answer.
async def test_concurrent_turns_wait_for_each_other() -> None:
    _session()
    first = _turn()
    assert await _send(first) == (["p hi"], None)
    second = asyncio.create_task(_send(_turn()))
    await asyncio.sleep(0.01)
    assert not second.done()
    await _answer(first, "r1")
    assert await second == (["hi"], "r1")


# Turn 1 is cancelled in flight -> the session is free again and turn 2 starts the conversation.
async def test_a_turn_cancelled_in_flight_gives_the_session_back_unchanged() -> None:
    _session()
    cancelled = _turn()
    await _send(cancelled)
    cancelled.on_request_finished()
    assert await _send(_turn()) == (["p hi"], None)


# Turn 1 is answered, turn 2 holds the session, then the worker ends turn 1's task -> turn 3 still waits for turn 2.
async def test_a_turn_ends_once() -> None:
    _session()
    first = _turn()
    await _send(first)
    await _answer(first)
    await _send(_turn())
    first.on_request_finished()
    with pytest.raises(asyncio.TimeoutError):
        await _send(_turn(), timeout=0.05)


# A new stage clears the sessions and registers "s" again while turn 1 is in flight -> turn 1 ends on the session it took,
# and the new stage's first turn starts from the prefix. Turn 1's info names its session, its round and the LoRA adapter.
async def test_a_turn_ends_on_the_session_it_took() -> None:
    old = _session()
    first = _turn()
    await _send(first)
    LocalUserSession.clear_instances()
    _session()
    info = await _answer(first, "r1")
    assert (info.extra_info["user_session"], info.extra_info["chat_round"], info.lora_adapter) == ("s", 1, "adapter")
    assert old.previous_response_id == "r1"
    assert await _send(_turn()) == (["p hi"], None)


# Storing turn 1's answer raises -> the error comes out and turn 2 still gets the session.
async def test_an_answer_that_cannot_be_stored_gives_the_session_back() -> None:
    _session()
    first = _turn(stateful=False)
    await _send(first)
    with patch("inference_perf.apis.user_session.ChatMessage", side_effect=RuntimeError("bad answer")):
        with pytest.raises(RuntimeError, match="bad answer"):
            await _answer(first)
    assert await _send(_turn(stateful=False)) == (["p hi"], None)


# A conversation of 1000 tokens in a session without a limit, or without a tokenizer to count with -> it goes on.
@pytest.mark.parametrize(("limit", "tokenizer"), [(None, WORDS), (10, None)], ids=["no-limit", "no-tokenizer"])
async def test_a_conversation_that_cannot_be_measured_goes_on(limit: Optional[int], tokenizer: Optional[MagicMock]) -> None:
    session = _session(limit, tokenizer)
    session.previous_response_id, session.context_tokens = "r1", 1000
    assert await _send(_turn()) == (["hi"], "r1")


# A 10-token conversation, 1 new token, 200 kept free and a request for 0 tokens, so for the client's 8 or 9: 219 or 220.
# Within a limit of 219 the first goes on and the second starts over.
async def test_a_request_for_no_tokens_counts_the_clients_max_tokens() -> None:
    for client_max_tokens, sent in ((8, (["hi"], "r1")), (9, (["p hi"], None))):
        session = _session(219)
        session.previous_response_id, session.context_tokens = "r1", 10
        assert await _send(_turn(max_tokens=0), client_max_tokens) == sent


# The answer "ok" is one token to the client. The conversation counts the server's output tokens, which include reasoning,
# and the client's one only when the server sends no integer.
@pytest.mark.parametrize(("output_tokens", "length"), [(50, 52), (0, 2), (None, 3), ("50", 3), (True, 3)])
async def test_the_conversation_counts_the_servers_output_tokens(output_tokens: object, length: int) -> None:
    session = _session()
    turn = _turn()
    await _send(turn)
    await _answer(turn, usage={"input_tokens": 2, "output_tokens": output_tokens})
    assert session.context_tokens == length


# A server that sends no integer input_tokens: the first turn, which holds the whole conversation, counts its own 2 tokens.
# A chained turn cannot count what the server keeps, so it fails, with the stream's text, and leaves the chain as it was.
@pytest.mark.parametrize("input_tokens", [None, "2", True])
async def test_a_chained_turn_needs_the_servers_input_tokens(input_tokens: object) -> None:
    session = _session()
    first, second = _turn(), _turn()
    await _send(first)
    info = await _answer(first, "r1", usage={"input_tokens": input_tokens}, streaming=True)
    assert info.input_tokens == 2
    await _send(second)
    with pytest.raises(InvalidResponseError, match="no usage.input_tokens") as failed:
        await _answer(second, "r2", usage={"input_tokens": input_tokens}, streaming=True)
    assert "response.completed" in failed.value.raw_content
    failure = await second.process_failure(None, STREAMING, None, failed.value)
    assert failure is not None and failure.input_tokens == 0
    assert session.previous_response_id == "r1"


# The mock client answers nothing and counts 0 tokens -> the conversation still grows by its words ("p hi", then "hi"
# again): 2, then 3. Within 208 tokens turn 3, at 3 + 1 + 4 + 200, goes on, and turn 4, one token longer, starts over.
# Without a tokenizer there is nothing to count with: 0.
async def test_a_mock_completion_counts_the_conversation() -> None:
    for tokenizer, expected in ((WORDS, [2, 3, 4, 2]), (None, [0, 0])):
        session = _session(208, tokenizer)
        lengths = []
        for _ in expected:
            turn = _turn(stateful=False)
            await _send(turn)
            turn.on_completion(InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=0))))
            lengths.append(session.context_tokens)
        assert lengths == expected
