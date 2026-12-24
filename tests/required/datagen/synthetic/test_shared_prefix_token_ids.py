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
"""Unit tests for shared_prefix prompts drawn as token ids: on api.type vllm_generate, single and multi-turn, and on
completion, multi-turn with return_token_ids."""

from itertools import islice
from typing import Iterator, List, Optional, Type
from unittest.mock import MagicMock

import pytest

from inference_perf.apis import ChatCompletionAPIData, CompletionAPIData, InferenceAPIData, VLLMGenerateAPIData
from inference_perf.apis.base import LazyLoadInferenceAPIData
from inference_perf.apis.completion_token_ids import UserSessionTokenIdCompletionAPIData
from inference_perf.apis.user_session import (
    LocalTokenIdUserSession,
    LocalUserSession,
    UserSessionCompletionAPIData,
    UserSessionVLLMGenerateAPIData,
)
from inference_perf.config import (
    APIConfig,
    APIType,
    DataConfig,
    DataGenType,
    Distribution,
    ImageDatagenConfig,
    SharedPrefix,
    SyntheticMultimodalDatagenConfig,
)
from inference_perf.datagen.synthetic.shared_prefix_datagen import SharedPrefixDataGenerator
from inference_perf.utils.custom_tokenizer import CustomTokenizer

VOCAB_SIZE = 1000
SPECIAL_IDS = [0, 1]


# A tokenizer over ids 0-999 whose ids 0 and 1 are special: [5, 6] decodes to "5 6", which counts 2 tokens.
def _tokenizer() -> MagicMock:
    hf_tokenizer = MagicMock()
    hf_tokenizer.vocab_size = VOCAB_SIZE
    hf_tokenizer.all_special_ids = SPECIAL_IDS
    hf_tokenizer.decode = MagicMock(side_effect=lambda ids, **kw: " ".join(str(token_id) for token_id in ids))
    tokenizer = MagicMock(spec=CustomTokenizer)
    tokenizer.get_tokenizer.return_value = hf_tokenizer
    tokenizer.count_tokens = MagicMock(side_effect=lambda text, **kw: len(text.split()))
    return tokenizer


# Empties the process-wide session registry before and after each test.
@pytest.fixture(autouse=True)
def _clear_sessions() -> Iterator[None]:
    LocalUserSession.clear_instances()
    yield
    LocalUserSession.clear_instances()


# 2 groups of 2 prompts each: an 8-id prefix per group, 4 question ids per prompt, 6 output tokens, seed 7, sent
# as api.type vllm_generate (or `api_type`), with `multimodal` on the prefix or on each request when given. With
# `return_token_ids`, streamed, which the option needs.
def _generator(
    enable_multi_turn_chat: bool = False,
    api_type: APIType = APIType.VLLMGenerate,
    prefix_multimodal: Optional[SyntheticMultimodalDatagenConfig] = None,
    payload_multimodal: Optional[SyntheticMultimodalDatagenConfig] = None,
    return_token_ids: bool = False,
) -> SharedPrefixDataGenerator:
    shared_prefix = SharedPrefix(
        num_groups=2,
        num_prompts_per_group=2,
        system_prompt_len=8,
        question_len=4,
        output_len=6,
        seed=7,
        enable_multi_turn_chat=enable_multi_turn_chat,
        multimodal=prefix_multimodal,
    )
    config = DataConfig(type=DataGenType.SharedPrefix, shared_prefix=shared_prefix, multimodal=payload_multimodal)
    api = APIConfig(type=api_type, streaming=return_token_ids, return_token_ids=return_token_ids)
    return SharedPrefixDataGenerator(api, config, _tokenizer())


# The first `n` requests the generator yields, loaded.
def _requests(generator: SharedPrefixDataGenerator, n: int) -> List[InferenceAPIData]:
    lazy = list(islice(generator.get_data(), n))
    assert all(isinstance(item, LazyLoadInferenceAPIData) for item in lazy)
    return [generator.load_lazy_data(item) for item in lazy if isinstance(item, LazyLoadInferenceAPIData)]


# One image per prompt.
def _one_image() -> SyntheticMultimodalDatagenConfig:
    return SyntheticMultimodalDatagenConfig(
        image=ImageDatagenConfig(count=Distribution(min=1, max=1, mean=1, std_dev=0), insertion_point=0.0)
    )


# Single turn -> each of the 4 prompts is a vllm_generate request asking for 6 tokens that sends 12 ids: its
# group's 8 prefix ids, then its 4 question ids, none of them special (0 or 1). The two prompts of a group share
# the prefix; the two groups' prefixes differ. No session is registered.
async def test_single_turn_sends_the_prefix_ids_then_the_question_ids() -> None:
    generator = _generator()

    requests = _requests(generator, 4)
    bodies = [await request.to_request_body("m", 16, ignore_eos=False, streaming=False) for request in requests]

    assert all(type(request) is VLLMGenerateAPIData for request in requests)
    assert [body["sampling_params"]["max_tokens"] for body in bodies] == [6, 6, 6, 6]
    for i, body in enumerate(bodies):
        assert body["token_ids"] == generator.prefix_ids[i] + generator.question_ids[i]
        assert len(generator.prefix_ids[i]) == 8 and len(generator.question_ids[i]) == 4
        assert all(1 < token_id < VOCAB_SIZE for token_id in body["token_ids"])
    prefixes = {
        group: [tuple(generator.prefix_ids[i]) for i in range(4) if generator.prompt_groups[i] == group] for group in (0, 1)
    }
    assert len(set(prefixes[0])) == 1 and len(set(prefixes[1])) == 1 and prefixes[0][0] != prefixes[1][0]
    assert sorted(generator.prompt_groups) == [0, 0, 1, 1]
    assert generator.prompts == [] and LocalUserSession._instances == {}


# Request i goes to worker i % 2 (one per group) with multi-turn, so all turns of a session run in the process that
# holds it; with a single turn it may go to any worker (-1).
@pytest.mark.parametrize(("enable_multi_turn_chat", "expected"), [(True, [0, 1, 0, 1, 0, 1]), (False, [-1] * 6)])
def test_multi_turn_pins_each_session_to_one_worker(enable_multi_turn_chat: bool, expected: List[int]) -> None:
    lazy = list(islice(_generator(enable_multi_turn_chat=enable_multi_turn_chat).get_data(), 6))

    assert [item.preferred_worker_id for item in lazy if isinstance(item, LazyLoadInferenceAPIData)] == expected


# Seed 7 twice -> the same prefix and question ids in the same order.
def test_the_ids_follow_the_seed() -> None:
    first, second = _generator(), _generator()

    assert first.prefix_ids == second.prefix_ids
    assert first.question_ids == second.question_ids
    assert first.prompt_groups == second.prompt_groups


# Multi-turn -> request 5 is round 1 (the second turn) of session 1: its own ids are prompt 1's 4 question ids,
# it asks for 6 tokens, and its session is a token-id session holding prompt 1's 8 prefix ids within the default
# 225000-token context. The 4 sessions are named <namespace>_user_session_0 to _3.
def test_multi_turn_sends_turns_of_token_id_sessions() -> None:
    generator = _generator(enable_multi_turn_chat=True)
    assert all(LocalUserSession._instances[session.user_session_id] is session for session in generator.user_sessions)

    request = _requests(generator, 6)[5]

    assert isinstance(request, UserSessionVLLMGenerateAPIData)
    assert request.token_ids == generator.question_ids[1]
    assert request.max_tokens == 6
    assert request.target_round == 1
    session = LocalUserSession._instances[request.user_session_id]
    assert isinstance(session, LocalTokenIdUserSession)
    assert session is generator.user_sessions[1]
    assert session.prefix_ids == generator.prefix_ids[1]
    assert session.max_model_len == 225000
    names = sorted(session.user_session_id for session in generator.user_sessions)
    assert names == [f"{generator.session_namespace}_user_session_{k}" for k in range(4)]


# Multi-turn, first turn of session 0 -> it sends prompt 0's prefix ids, then its question ids, as a single-turn
# request does.
async def test_a_first_turn_sends_the_prefix_ids_then_the_question_ids() -> None:
    generator = _generator(enable_multi_turn_chat=True)

    body = await _requests(generator, 1)[0].to_request_body("m", 16, ignore_eos=False, streaming=False)

    assert body["token_ids"] == generator.prefix_ids[0] + generator.question_ids[0]


# Multi-turn completion with return_token_ids -> the first turn of session 0 is a completion whose prompt is prompt 0's
# 8 prefix ids, then its 4 question ids, asking for 6 tokens, and its session is a token-id session.
async def test_a_completion_session_is_kept_in_token_ids_with_return_token_ids() -> None:
    generator = _generator(enable_multi_turn_chat=True, api_type=APIType.Completion, return_token_ids=True)

    request = _requests(generator, 1)[0]
    body = await request.to_request_body("m", 16, ignore_eos=False, streaming=True)

    assert isinstance(request, UserSessionTokenIdCompletionAPIData)
    assert isinstance(LocalUserSession._instances[request.user_session_id], LocalTokenIdUserSession)
    assert len(generator.prefix_ids[0]) == 8 and len(generator.question_ids[0]) == 4
    assert body["prompt"] == generator.prefix_ids[0] + generator.question_ids[0]
    assert body["max_tokens"] == 6


# Without return_token_ids, with a single turn, or on chat, requests stay text. vllm_generate sessions keep their class.
@pytest.mark.parametrize(
    ("api_type", "return_token_ids", "enable_multi_turn_chat", "expected"),
    [
        (APIType.Completion, False, True, UserSessionCompletionAPIData),
        (APIType.Completion, True, False, CompletionAPIData),
        (APIType.Chat, True, False, ChatCompletionAPIData),
        (APIType.VLLMGenerate, False, True, UserSessionVLLMGenerateAPIData),
    ],
    ids=["no-return-token-ids", "single-turn", "chat", "vllm-generate"],
)
def test_other_requests_keep_their_class(
    api_type: APIType, return_token_ids: bool, enable_multi_turn_chat: bool, expected: Type[InferenceAPIData]
) -> None:
    generator = _generator(enable_multi_turn_chat, api_type, return_token_ids=return_token_ids)

    assert type(_requests(generator, 1)[0]) is expected


# Session 0 has a finished turn; a stage boundary then clears the registry -> session 0's next request gets a new
# token-id session with the same prefix ids and no turns, registered under the same name.
def test_a_new_stage_restarts_each_session_at_its_prefix() -> None:
    generator = _generator(enable_multi_turn_chat=True)
    old = generator.user_sessions[0]
    assert isinstance(old, LocalTokenIdUserSession)
    old.turn_ids.append([7, 7])
    LocalUserSession.clear_instances()

    request = _requests(generator, 5)[4]

    assert isinstance(request, UserSessionVLLMGenerateAPIData)
    session = LocalUserSession._instances[request.user_session_id]
    assert request.user_session_id == old.user_session_id
    assert isinstance(session, LocalTokenIdUserSession)
    assert session is not old and session is generator.user_sessions[0]
    assert session.prefix_ids == generator.prefix_ids[0]
    assert session.turn_ids == []


# api.type vllm_generate with an image on the shared prefix, or on each request -> refused: the route takes
# token ids only.
@pytest.mark.parametrize("where", ["prefix", "payload"])
def test_multimodal_is_refused(where: str) -> None:
    with pytest.raises(
        ValueError,
        match=r"^shared_prefix multimodal is not supported with api\.type vllm_generate, which takes token ids only$",
    ):
        if where == "prefix":
            _generator(prefix_multimodal=_one_image())
        else:
            _generator(payload_multimodal=_one_image())


# api.type chat with enable_multi_turn_chat -> refused, naming the two API types multi-turn supports.
def test_multi_turn_names_the_api_types_it_supports() -> None:
    with pytest.raises(
        ValueError, match=r"^shared_prefix enable_multi_turn_chat supports only api\.type completion or vllm_generate$"
    ):
        _generator(enable_multi_turn_chat=True, api_type=APIType.Chat)
