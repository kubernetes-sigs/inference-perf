# Copyright 2026 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for conversation replay text that would end in a partial character.

A random token id can hold only part of a multi-byte character and decode to U+FFFD.
These tests check that generated replay text does not end in one, and that the fix
draws nothing extra from the seeded RNG.
"""

from dataclasses import dataclass, field
from typing import Generator, List, Optional
from unittest.mock import MagicMock

import pytest

from inference_perf.apis.user_session import LocalUserSession
from inference_perf.config import (
    APIConfig,
    APIType,
    ConversationReplayConfig,
    CustomTokenizerConfig,
    DataConfig,
    DataGenType,
    Distribution,
)
from inference_perf.datagen.datagen_utils import strip_trailing_partial_char
from inference_perf.datagen.replay.conversation_replay_datagen import ConversationReplayDataGenerator
from inference_perf.utils.custom_tokenizer import CustomTokenizer


# LocalUserSession keeps a process-wide registry of sessions; empty it around every test.
@pytest.fixture(autouse=True)
def _clear_user_session_registry() -> Generator[None, None, None]:
    LocalUserSession.clear_instances()
    yield
    LocalUserSession.clear_instances()


# Records what the fake tokenizer decoded: the id list of every decode call and its text.
@dataclass
class DecodeLog:
    decoded_ids: List[List[int]] = field(default_factory=list)
    raw_texts: List[str] = field(default_factory=list)


# Fake tokenizer with 20 ids, one token per space-separated word. An id decodes to its number,
# except ids in `partial_ids`, which decode to "<id>\ufffd" like an id holding part of a
# multi-byte character. Returns the tokenizer and the log of its decode calls.
def _make_tokenizer(partial_ids: frozenset[int]) -> tuple[MagicMock, DecodeLog]:
    log = DecodeLog()

    def decode(tokens: List[int], **kwargs: object) -> str:
        text = " ".join(f"{t}\ufffd" if t in partial_ids else str(t) for t in tokens)
        log.decoded_ids.append(list(tokens))
        log.raw_texts.append(text)
        return text

    hf_tokenizer = MagicMock()
    hf_tokenizer.vocab_size = 20
    hf_tokenizer.decode.side_effect = decode
    tokenizer = MagicMock()
    tokenizer.get_tokenizer.return_value = hf_tokenizer
    tokenizer.count_tokens.side_effect = lambda text, **kwargs: len(text.split())
    return tokenizer, log


# Builds a replay generator: seed 7, 6 conversations of 3 turns, an 8-token shared prompt,
# 1 to 4 token dynamic prompts and 1 to 6 token turn prompts.
def _make_generator(tokenizer: Optional[CustomTokenizer], seed: int = 7) -> ConversationReplayDataGenerator:
    cr_config = ConversationReplayConfig(
        seed=seed,
        num_conversations=6,
        shared_system_prompt_len=8,
        dynamic_system_prompt_len=Distribution(type="uniform", min=1, max=4),
        turns_per_conversation=Distribution(type="uniform", min=3, max=3),
        input_tokens_per_turn=Distribution(type="uniform", min=1, max=6),
        output_tokens_per_turn=Distribution(type="uniform", min=8, max=8),
    )
    data_config = DataConfig(type=DataGenType.ConversationReplay, conversation_replay=cr_config)
    return ConversationReplayDataGenerator(APIConfig(type=APIType.Completion), data_config, tokenizer)


# "12 7\ufffd" loses its one trailing U+FFFD and "12 7\ufffd\ufffd" loses both: each gives "12 7".
@pytest.mark.parametrize("text", ["12 7\ufffd", "12 7\ufffd\ufffd"])
def test_strip_trailing_partial_char_removes_every_trailing_replacement_char(text: str) -> None:
    assert strip_trailing_partial_char(text) == "12 7"


# A U+FFFD at the start or in the middle is not touched: "\ufffd12 7", "7\ufffd 12", "12 7" and ""
# come back unchanged.
@pytest.mark.parametrize("text", ["\ufffd12 7", "7\ufffd 12", "12 7", ""])
def test_strip_trailing_partial_char_keeps_text_that_does_not_end_in_one(text: str) -> None:
    assert strip_trailing_partial_char(text) == text


# A text of only U+FFFD is returned as is ("\ufffd" and "\ufffd\ufffd"), not as "": a
# one-token prompt must not become an empty prompt.
@pytest.mark.parametrize("text", ["\ufffd", "\ufffd\ufffd"])
def test_strip_trailing_partial_char_keeps_text_made_only_of_replacement_chars(text: str) -> None:
    assert strip_trailing_partial_char(text) == text


# Ids 0..4 of 20 are partial characters, so about a quarter of the decoded texts end in
# U+FFFD. Every turn prompt and dynamic system prompt in the blueprints is the decoded text
# without its trailing U+FFFD, and none ends in U+FFFD. The shared prompt is stripped too.
def test_blueprint_texts_do_not_end_in_replacement_char() -> None:
    tokenizer, log = _make_tokenizer(frozenset(range(5)))

    generator = _make_generator(tokenizer)

    raw_texts = log.raw_texts
    assert sum(text.endswith("\ufffd") for text in raw_texts) >= 3
    # Decode order: the shared prompt, then per conversation the dynamic prompt and its turns.
    produced = []
    for bp in generator.blueprints:
        produced.append(bp.dynamic_system_prompt)
        produced.extend(bp.turn_prompts)
    assert produced == [strip_trailing_partial_char(text) for text in raw_texts[1:]]
    assert not any(text.endswith("\ufffd") for text in produced)
    assert generator.blueprints[0].system_prompt.startswith(strip_trailing_partial_char(raw_texts[0]) + " ")


# Seed stability: with ids 0..4 partial and with no partial id, the generator decodes the
# same id lists in the same order and leaves its RNG in the same state. The fix samples nothing.
def test_partial_chars_do_not_change_the_seeded_random_stream() -> None:
    with_partial, log_a = _make_tokenizer(frozenset(range(5)))
    without_partial, log_b = _make_tokenizer(frozenset())

    generator_a = _make_generator(with_partial)
    LocalUserSession.clear_instances()
    generator_b = _make_generator(without_partial)

    assert log_a.decoded_ids == log_b.decoded_ids
    assert generator_a.rng.bit_generator.state == generator_b.rng.bit_generator.state


# The shared system prompt of a later stage comes from its own derived RNG. With every id
# partial except 19, the 8-token stage-1 prompt is the decoded text without its trailing U+FFFD.
def test_later_stage_shared_prompt_does_not_end_in_replacement_char() -> None:
    tokenizer, log = _make_tokenizer(frozenset(range(19)))
    generator = _make_generator(tokenizer)

    shared_prompt = generator._get_or_generate_shared_prompt(1)

    raw = log.raw_texts[-1]
    assert raw.endswith("\ufffd")
    assert shared_prompt == raw.rstrip("\ufffd")


# Real gpt2 tokenizer, seed 0, 50 conversations: before the fix turn 2 of conversation 37
# ends in U+FFFD (its last id is part of a multi-byte character). After it no turn prompt does.
def test_gpt2_turn_prompts_do_not_end_in_replacement_char() -> None:
    tokenizer = CustomTokenizer(CustomTokenizerConfig(pretrained_model_name_or_path="gpt2"))
    cr_config = ConversationReplayConfig(
        seed=0,
        num_conversations=50,
        shared_system_prompt_len=1024,
        dynamic_system_prompt_len=Distribution(type="normal", min=50, max=200, mean=100, std_dev=30),
        turns_per_conversation=Distribution(type="normal", min=3, max=5, mean=4, std_dev=1),
        input_tokens_per_turn=Distribution(type="normal", min=10, max=100, mean=50, std_dev=20),
        output_tokens_per_turn=Distribution(type="normal", min=10, max=100, mean=50, std_dev=20),
    )
    data_config = DataConfig(type=DataGenType.ConversationReplay, conversation_replay=cr_config)

    generator = ConversationReplayDataGenerator(APIConfig(type=APIType.Completion), data_config, tokenizer)

    ending = [
        (bp.conversation_id, turn)
        for bp in generator.blueprints
        for turn, prompt in enumerate(bp.turn_prompts)
        if prompt.endswith("\ufffd")
    ]
    assert ending == []
