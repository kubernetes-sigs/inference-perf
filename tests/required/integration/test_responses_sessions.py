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

from typing import Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest
from fake_responses_server import FakeResponsesServer, Message
from openai_client_harness import run_request_against

from inference_perf.apis import LazyLoadInferenceAPIData, RequestLifecycleMetric
from inference_perf.config import APIConfig, APIType, Config, DataConfig, DataGenType, ResponsesConfig, SharedPrefix
from inference_perf.datagen.synthetic.shared_prefix_datagen import SharedPrefixDataGenerator

# What one request sent: its input messages, and its store and previous_response_id as far as the body has them.
Sent = Tuple[List[Message], Dict[str, object]]


# Sends three turns of one session: a 5-word prefix, then the same 3-word message each turn, within `limit` tokens.
# `stateful` None leaves api.responses out. The server fails request `fail` and answers without ids when `with_ids` is
# False. Returns the first turn's message (prefix and own text), the own message alone, each request and its metric.
async def _three_turns(
    stateful: Optional[bool],
    streaming: bool = False,
    limit: int = 1000,
    fail: int = 0,
    with_ids: bool = True,
    multi_turn: bool = True,
) -> Tuple[Message, Message, List[Sent], List[RequestLifecycleMetric]]:
    tokenizer = MagicMock()
    tokenizer.count_tokens.side_effect = lambda text, **_: len(text.split())
    hf_tokenizer = tokenizer.get_tokenizer.return_value = MagicMock(vocab_size=100)
    hf_tokenizer.decode.side_effect = lambda ids, **_: " ".join(f"w{token_id}" for token_id in ids)
    hf_tokenizer.batch_decode.side_effect = lambda batch, **_: [f"w{ids}" for ids in batch]
    options = None if stateful is None else ResponsesConfig(stateful=stateful)
    api = APIConfig(type=APIType.Responses, streaming=streaming, responses=options)
    lengths = {"system_prompt_len": 5, "question_len": 3, "output_len": 10, "max_model_len": limit}
    one_session = {"num_groups": 1, "num_prompts_per_group": 1, "enable_multi_turn_chat": multi_turn, **lengths}
    data = DataConfig(type=DataGenType.SharedPrefix, shared_prefix=SharedPrefix.model_validate(one_session))
    generator = SharedPrefixDataGenerator(api, data, tokenizer)
    async with FakeResponsesServer(fail=fail, with_ids=with_ids) as server:
        turns = [generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=i)) for i in range(3)]
        metrics = [await run_request_against(server.base_url, api, turn) for turn in turns]
    shown = ("store", "previous_response_id")
    sent = [(served.sent, {k: v for k, v in served.options.items() if k in shown}) for served in server.served]
    return ("user", generator.prompts[0]), ("user", generator.question_texts[0]), sent, metrics


# Stateless, turn 3 resends the prefix, both earlier messages and both answers, and names no previous response. Stateful,
# it sends its own message and the id of turn 2's response. The server reads the same 8, 12 and 16 tokens either way,
# streamed or not. Without api.responses the mode is stateless.
@pytest.mark.parametrize("streaming", [True, False], ids=["streaming", "unary"])
async def test_both_modes_send_the_same_conversation(streaming: bool) -> None:
    for stateful in (False, None):
        first, own, sent, metrics = await _three_turns(stateful, streaming)
        a1, a2 = ("assistant", "a1"), ("assistant", "a2")
        assert sent == [(texts, {"store": False}) for texts in ([first], [first, a1, own], [first, a1, own, a2, own])]
        assert [metric.info.input_tokens for metric in metrics] == [8, 12, 16]
    first, own, sent, metrics = await _three_turns(True, streaming)
    assert sent == [
        ([first], {"store": True}),
        ([own], {"store": True, "previous_response_id": "resp_1"}),
        ([own], {"store": True, "previous_response_id": "resp_2"}),
    ]
    assert [metric.info.input_tokens for metric in metrics] == [8, 12, 16]


# Without multi-turn there is no conversation: each request is the prefix and its own message.
async def test_single_turn_requests_stand_alone() -> None:
    first, _, sent, _ = await _three_turns(stateful=False, multi_turn=False)
    assert sent == [([first], {"store": False})] * 3


# Turn 2 gets a 500 -> turn 3 goes on from turn 1's answer, the last one the server gave: chained on its id, or resent.
async def test_a_failed_turn_leaves_the_conversation_at_the_last_answer() -> None:
    _, own, sent, metrics = await _three_turns(stateful=True, fail=2)
    assert [metric.error is None for metric in metrics] == [True, False, True]
    assert sent[2] == ([own], {"store": True, "previous_response_id": "resp_1"})
    first, own, sent, metrics = await _three_turns(stateful=False, fail=2)
    assert [metric.error is None for metric in metrics] == [True, False, True]
    assert sent[2] == ([first, ("assistant", "a1"), own], {"store": False})


# After turn 1 the conversation is 9 tokens. Turn 2 adds 3 and asks for 10, with 200 kept free: 222. A limit of 221
# starts every turn over from the prefix. A limit of 222 lets turn 2 go on, and turn 3, at 13 + 3 + 10 + 200, starts over.
async def test_a_conversation_that_outgrows_max_model_len_starts_over() -> None:
    for stateful in (True, False):
        first, _, sent, _ = await _three_turns(stateful, limit=221)
        assert sent == [([first], {"store": stateful})] * 3
        first, own, sent, _ = await _three_turns(stateful, limit=222)
        chained = ([own], {"store": True, "previous_response_id": "resp_1"})
        resent = ([first, ("assistant", "a1"), own], {"store": False})
        start = ([first], {"store": stateful})
        assert sent == [start, chained if stateful else resent, start]


# A stored response without an id cannot be chained on, so the turn fails rather than the next one losing its history,
# and a stream's text is kept with the failure. The stateless mode needs no id.
@pytest.mark.parametrize("streaming", [True, False], ids=["streaming", "unary"])
async def test_only_a_stateful_response_needs_an_id(streaming: bool) -> None:
    _, _, _, metrics = await _three_turns(stateful=True, streaming=streaming, with_ids=False)
    assert [metric.error.error_type for metric in metrics if metric.error] == ["InvalidResponseError"] * 3
    assert all("a1" in str(metric.response_data) for metric in metrics)
    _, _, _, metrics = await _three_turns(stateful=False, streaming=streaming, with_ids=False)
    assert [metric.error for metric in metrics] == [None] * 3


# responses options with another api.type -> refused. stateful -> refused unless data.type is shared_prefix with multi-turn
# on, and on the mock server type, which returns no response. Loads: stateful where turns chain, and stateful off anywhere.
def test_config_refuses_stateful_where_nothing_chains() -> None:
    with pytest.raises(ValueError, match="responses options are only valid when type is 'responses'"):
        APIConfig(type=APIType.Chat, responses=ResponsesConfig())
    api = {"type": "responses", "responses": {"stateful": True}}
    multi_turn = {"shared_prefix": {"enable_multi_turn_chat": True}}
    for data in (
        {"type": "mock"},
        {"type": "mock", **multi_turn},
        {"type": "shared_prefix"},
        {"type": "shared_prefix", "shared_prefix": {"enable_multi_turn_chat": False}},
    ):
        with pytest.raises(ValueError, match="api.responses.stateful requires data.type 'shared_prefix'"):
            Config.model_validate({"api": api, "data": data})
    chains = {"api": api, "data": {"type": "shared_prefix", **multi_turn}}
    with pytest.raises(ValueError, match="api.responses.stateful is not supported with server.type 'mock'"):
        Config.model_validate({**chains, "server": {"type": "mock", "base_url": "http://localhost"}})
    Config.model_validate(chains)
    Config.model_validate({**chains, "server": {"type": "vllm", "base_url": "http://localhost"}})
    Config.model_validate({"api": {**api, "responses": {"stateful": False}}, "data": {"type": "mock"}})
