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
"""Multi-turn shared_prefix on /v1/responses, stateless and stateful, against a fake server that stores responses (#765)."""

import json
from typing import Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from openai_client_harness import run_request_against

from inference_perf.apis import LazyLoadInferenceAPIData, RequestLifecycleMetric
from inference_perf.config import APIConfig, APIType, Config, DataConfig, DataGenType, ResponsesConfig, SharedPrefix
from inference_perf.datagen.synthetic.shared_prefix_datagen import SharedPrefixDataGenerator


# Sends three turns of one session: a 5-word prefix, then the same 3-word message each turn, within `limit` tokens. The
# server answers request n with "a<n>", stores the conversation when asked to, counts words as tokens, fails request
# `fail` with a 500 and an unknown previous_response_id with a 404. Returns the first turn's text (prefix and message),
# the message, each request's input texts, store and previous_response_id, and the metrics.
async def _three_turns(
    stateful: bool, streaming: bool = False, limit: int = 1000, fail: int = 0, with_ids: bool = True, multi_turn: bool = True
) -> Tuple[str, str, List[Tuple[List[str], bool, Optional[str]]], List[RequestLifecycleMetric]]:
    sent: List[Tuple[List[str], bool, Optional[str]]] = []
    stored: Dict[Optional[str], List[str]] = {None: []}

    async def respond(request: web.Request) -> web.Response:
        body = await request.json()
        previous = body.get("previous_response_id")
        sent.append(([item["content"] for item in body["input"]], body["store"], previous))
        n = len(sent)
        if n == fail or previous not in stored:
            return web.json_response({"error": {"message": "failed"}}, status=500 if n == fail else 404)
        conversation = stored[previous] + sent[-1][0]
        if body["store"]:
            stored[f"resp_{n}"] = [*conversation, f"a{n}"]
        usage = {"input_tokens": len(" ".join(conversation).split()), "output_tokens": 1}
        output = [{"type": "message", "content": [{"type": "output_text", "text": f"a{n}"}]}]
        done = {"id": f"resp_{n}" if with_ids else None, "status": "completed", "output": output, "usage": usage}
        if not body["stream"]:
            return web.json_response(done)
        events = [{"type": "response.output_text.delta", "delta": f"a{n}"}, {"type": "response.completed", "response": done}]
        return web.Response(text="".join(f"data: {json.dumps(e)}\n\n" for e in events), content_type="text/event-stream")

    tokenizer = MagicMock()
    tokenizer.count_tokens.side_effect = lambda text, **_: len(text.split())
    hf_tokenizer = tokenizer.get_tokenizer.return_value = MagicMock(vocab_size=100)
    hf_tokenizer.decode.side_effect = lambda ids, **_: " ".join(f"w{token_id}" for token_id in ids)
    hf_tokenizer.batch_decode.side_effect = lambda batch, **_: [f"w{ids}" for ids in batch]
    api = APIConfig(type=APIType.Responses, streaming=streaming, responses=ResponsesConfig(stateful=stateful))
    lengths = {"system_prompt_len": 5, "question_len": 3, "output_len": 10, "max_model_len": limit}
    one_session = {"num_groups": 1, "num_prompts_per_group": 1, "enable_multi_turn_chat": multi_turn, **lengths}
    data = DataConfig(type=DataGenType.SharedPrefix, shared_prefix=SharedPrefix.model_validate(one_session))
    generator = SharedPrefixDataGenerator(api, data, tokenizer)
    app = web.Application()
    app.router.add_post("/v1/responses", respond)
    async with TestServer(app) as server:
        turns = [generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=i)) for i in range(3)]
        metrics = [await run_request_against(str(server.make_url("")), api, turn) for turn in turns]
    return generator.prompts[0], generator.question_texts[0], sent, metrics


# Stateless, turn 3 resends the prefix, both earlier messages and both answers. Stateful, it sends its own message and
# the id of turn 2's response. The server reads the same 8, 12 and 16 tokens either way, streamed or not.
@pytest.mark.parametrize("streaming", [True, False], ids=["streaming", "unary"])
async def test_both_modes_send_the_same_conversation(streaming: bool) -> None:
    first, own, sent, metrics = await _three_turns(stateful=False, streaming=streaming)
    assert sent == [(texts, False, None) for texts in ([first], [first, "a1", own], [first, "a1", own, "a2", own])]
    assert [metric.info.input_tokens for metric in metrics] == [8, 12, 16]
    first, own, sent, metrics = await _three_turns(stateful=True, streaming=streaming)
    assert sent == [([first], True, None), ([own], True, "resp_1"), ([own], True, "resp_2")]
    assert [metric.info.input_tokens for metric in metrics] == [8, 12, 16]


# Without multi-turn there is no conversation: each request is the prefix and its own message.
async def test_single_turn_requests_stand_alone() -> None:
    first, _, sent, _ = await _three_turns(stateful=False, multi_turn=False)
    assert sent == [([first], False, None)] * 3


# Turn 2 gets a 500 -> turn 3 chains on turn 1's response, the last one the server answered.
async def test_a_failed_turn_leaves_the_chain_at_the_last_answer() -> None:
    _, own, sent, metrics = await _three_turns(stateful=True, fail=2)
    assert [metric.error is None for metric in metrics] == [True, False, True]
    assert sent[2] == ([own], True, "resp_1")


# After turn 1 the conversation is 9 tokens; turn 2 adds 3 and asks for 10, with 200 kept free: 222. A limit of 222
# keeps the chain for turn 2, a limit of 221 starts every turn over from the prefix, in both modes.
@pytest.mark.parametrize("stateful", [True, False], ids=["stateful", "stateless"])
async def test_a_conversation_that_outgrows_max_model_len_starts_over(stateful: bool) -> None:
    first, _, sent, _ = await _three_turns(stateful, limit=221)
    assert sent == [([first], stateful, None)] * 3
    _, _, sent, _ = await _three_turns(stateful, limit=222)
    assert sent[1] != sent[0]


# A stored response without an id cannot be chained on -> the turn fails, rather than the next one losing its history.
async def test_a_stateful_response_without_an_id_fails() -> None:
    _, _, _, metrics = await _three_turns(stateful=True, with_ids=False)
    assert [metric.error.error_type for metric in metrics if metric.error] == ["InvalidResponseError"] * 3


# responses options with another api.type, or stateful without multi-turn shared_prefix -> refused when loading.
def test_config_refuses_stateful_where_nothing_chains() -> None:
    with pytest.raises(ValueError, match="responses options are only valid when type is 'responses'"):
        APIConfig(type=APIType.Chat, responses=ResponsesConfig())
    api = {"type": "responses", "responses": {"stateful": True}}
    for data in ({"type": "mock"}, {"type": "shared_prefix", "shared_prefix": {"enable_multi_turn_chat": False}}):
        with pytest.raises(ValueError, match="api.responses.stateful requires data.type 'shared_prefix'"):
            Config.model_validate({"api": api, "data": data})
