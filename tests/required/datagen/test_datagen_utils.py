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

import numpy as np
import pytest
from typing import Any, List
from inference_perf.config import CustomTokenizerConfig
from inference_perf.datagen.datagen_utils import (
    build_word_start_token_ids,
    converge_to_exact_length_text,
    generate_random_exact_length_text,
    init_vocab_sampling,
    random_token_ids,
)
from inference_perf.datagen.synthetic.shared_prefix_datagen import SharedPrefixDataGenerator
from inference_perf.datagen.synthetic.synthetic_datagen import SyntheticDataGenerator
from inference_perf.utils.custom_tokenizer import CustomTokenizer


class DummyTokenizer:
    vocab_size = 1000
    all_special_ids = [1, 2, 3]

    def encode(self, text: str) -> list[int]:
        try:
            return [int(t) for t in text.split()]
        except ValueError:
            return [4, 5, 6]

    def decode(self, tokens: list[int], **kwargs: object) -> str:
        return " ".join(str(t) for t in tokens)


class DummyCustomTokenizer(CustomTokenizer):
    def __init__(self) -> None:
        pass

    def get_tokenizer(self) -> Any:
        return DummyTokenizer()

    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())


def test_generate_exact_length_text_success() -> None:
    tokenizer = DummyCustomTokenizer()
    target_len = 5
    initial_tokens = [10, 20, 30]  # len 3

    def adjust_tokens(current_tokens: List[int], current_len: int, target_len: int) -> List[int]:
        if current_len < target_len:
            current_tokens.append(40)
        return current_tokens

    result, ids = converge_to_exact_length_text(
        tokenizer=tokenizer,
        target_len=target_len,
        initial_tokens=initial_tokens,
        adjust_tokens_fn=adjust_tokens,
    )

    assert tokenizer.count_tokens(result) == target_len
    assert result == "10 20 30 40 40"  # initial 3 + 2 added
    assert ids == [10, 20, 30, 40, 40]


def test_generate_exact_length_text_failure() -> None:
    tokenizer = DummyCustomTokenizer()
    target_len = 5
    initial_tokens = [10, 20, 30]

    # Callback does nothing, so it will never converge
    def adjust_tokens(current_tokens: List[int], current_len: int, target_len: int) -> List[int]:
        return current_tokens

    with pytest.raises(ValueError, match="Could not generate a prompt of exactly 5 tokens after 20 attempts"):
        converge_to_exact_length_text(
            tokenizer=tokenizer,
            target_len=target_len,
            initial_tokens=initial_tokens,
            adjust_tokens_fn=adjust_tokens,
        )


def test_generate_exact_length_text_zero_len() -> None:
    tokenizer = DummyCustomTokenizer()
    result, ids = converge_to_exact_length_text(
        tokenizer=tokenizer,
        target_len=0,
        initial_tokens=[10],
        adjust_tokens_fn=lambda c, _, __: c,
    )
    assert result == ""
    assert ids == []


def test_generate_exact_length_text_with_wrap_fn() -> None:
    tokenizer = DummyCustomTokenizer()

    # Wrapper adds a fixed 2-word overhead, mimicking a chat template.
    def wrap(text: str) -> str:
        return f"<open> {text} <close>"

    def adjust_tokens(current_tokens: List[int], current_len: int, target_len: int) -> List[int]:
        diff = current_len - target_len
        if diff > 0:
            return current_tokens[:-diff]
        return current_tokens + [40] * -diff

    result, ids = converge_to_exact_length_text(
        tokenizer=tokenizer,
        target_len=5,
        initial_tokens=[10, 20, 30, 40, 50],
        adjust_tokens_fn=adjust_tokens,
        wrap_fn=wrap,
    )

    # target_len applies to the WRAPPED text, which is what gets returned.
    assert tokenizer.count_tokens(result, add_special_tokens=False) == 5
    assert result == "<open> 10 20 30 <close>"
    assert ids == [10, 20, 30]


# Fake tokenizer: ids are counted one per token, except that an id divisible by 5 in the
# second-to-last position merges with the token after it, so [..., 10, 7] counts 1 more.
class MergingCustomTokenizer(DummyCustomTokenizer):
    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        ids = [int(t) for t in text.split()]
        return len(ids) + (1 if len(ids) >= 2 and ids[-2] % 5 == 0 else 0)


# Seeds 3, 4 and 14 with target_len=8: before the fix the loop bounces between 7 and 9
# tokens and raises ValueError. After it the text counts exactly 8, and the escape only drops
# and resamples the tail: the leading ids are the ones first sampled from the same rng.
@pytest.mark.parametrize("seed", [3, 4, 14])
def test_generate_random_exact_length_text_escapes_merge_oscillation(seed: int) -> None:
    tokenizer = MergingCustomTokenizer()
    valid_token_ids = np.arange(10, 500)
    target_len = 8
    initial = random_token_ids(np.random.default_rng(seed), valid_token_ids, target_len)

    text, ids = generate_random_exact_length_text(np.random.default_rng(seed), valid_token_ids, tokenizer, target_len)

    assert tokenizer.count_tokens(text) == target_len
    # At most one id is lost to a merge, so the ids are target_len or target_len - 1 long.
    assert len(ids) in (target_len - 1, target_len)
    assert ids[: target_len - 3] == initial[: target_len - 3]


# Same oscillation in the shared-prefix suffix sampler, which has its own pad/trim loop and must
# keep its word-start first id.
@pytest.mark.parametrize("seed", [3, 4, 14])
def test_sample_suffix_ids_escapes_merge_oscillation(seed: int) -> None:
    tokenizer = MergingCustomTokenizer()
    generator = object.__new__(SharedPrefixDataGenerator)
    generator.rng = np.random.default_rng(seed)
    generator.tokenizer = tokenizer
    generator.valid_token_ids = np.arange(10, 500)
    generator.word_start_token_ids = np.arange(10, 20)
    target_len = 8

    probe = np.random.default_rng(seed)
    first_id = int(probe.choice(generator.word_start_token_ids))
    initial = [first_id] + random_token_ids(probe, generator.valid_token_ids, target_len - 1)

    ids = generator._sample_suffix_ids(target_len)

    assert tokenizer.count_tokens(" ".join(str(i) for i in ids)) == target_len
    assert ids[0] == first_id
    assert ids[: target_len - 3] == initial[: target_len - 3]


# Fake tokenizer: every id decodes to " <id>" (a word start) and counts one token per
# whitespace-separated word, except ids in `split_ids` (default {13}), which decode to
# " 13 x" and so re-tokenize to two tokens, like a gpt2 id that decodes to an incomplete
# UTF-8 sequence. With word_start=False there is no leading space (" 12" -> "12",
# " 13 x" -> "13 x"), like T5, ALBERT or BERT, where no single id decodes with leading
# whitespace.
class SplittingTokenizer:
    name_or_path = "fake/splitting"

    def __init__(self, split_ids: frozenset[int], word_start: bool) -> None:
        self.split_ids = split_ids
        self.prefix = " " if word_start else ""

    def decode(self, tokens: list[int], **kwargs: object) -> str:
        return self.prefix + " ".join(f"{t} x" if t in self.split_ids else str(t) for t in tokens)


class SplittingCustomTokenizer(DummyCustomTokenizer):
    def __init__(self, split_ids: frozenset[int] = frozenset({13}), word_start: bool = True) -> None:
        self.hf_tokenizer = SplittingTokenizer(split_ids, word_start)

    def get_tokenizer(self) -> Any:
        return self.hf_tokenizer


# valid ids [12, 13, 14]: all three decode with a leading space, but " 13 x" counts 2 tokens.
# The word-start pool is [12, 14]; before the fix it also held 13.
def test_build_word_start_token_ids_drops_ids_that_split_on_retokenize() -> None:
    pool = build_word_start_token_ids(SplittingCustomTokenizer(), np.array([12, 13, 14]))

    assert pool.tolist() == [12, 14]


# valid ids [13, 14] and a length-1 suffix: with 13 in the word-start pool the sampler
# draws it for seed 1, the suffix counts 2 tokens and the loop raises ValueError after
# 20 attempts. With the pool built by build_word_start_token_ids only 14 is left, so the
# suffix is [14] and counts exactly 1 token.
def test_sample_suffix_ids_length_one_converges_with_built_pool() -> None:
    tokenizer = SplittingCustomTokenizer()
    generator = object.__new__(SharedPrefixDataGenerator)
    generator.rng = np.random.default_rng(1)
    generator.tokenizer = tokenizer
    generator.valid_token_ids = np.array([13, 14])
    generator.word_start_token_ids = build_word_start_token_ids(tokenizer, generator.valid_token_ids)

    ids = generator._sample_suffix_ids(1)

    assert ids == [14]
    assert tokenizer.count_tokens(tokenizer.get_tokenizer().decode(ids)) == 1


# Real gpt2 tokenizer (#1093): ids 20174 and 34504 decode to " 裏" plus an incomplete UTF-8
# byte and re-tokenize to [6438, 4210], two tokens. They must not be in the word-start pool,
# while an ordinary word start such as 262 (" the") stays in it.
def test_build_word_start_token_ids_gpt2_excludes_split_ids() -> None:
    tokenizer = CustomTokenizer(CustomTokenizerConfig(pretrained_model_name_or_path="gpt2"))
    valid_token_ids = np.array([262, 20174, 34504], dtype=np.int64)

    pool = build_word_start_token_ids(tokenizer, valid_token_ids)

    assert pool.tolist() == [262]


# valid ids [12, 13, 14] with no word starts ("12", "13 x", "14"): the pool falls back to the
# ids that re-tokenize to one token, [12, 14]. Before the fix it fell back to all three.
def test_build_word_start_token_ids_fallback_drops_ids_that_split_on_retokenize() -> None:
    tokenizer = SplittingCustomTokenizer(word_start=False)

    pool = build_word_start_token_ids(tokenizer, np.array([12, 13, 14]))

    assert pool.tolist() == [12, 14]


# valid ids [12, 13] that both decode to "<id> x" (two tokens) and none with leading
# whitespace: no id can start a one-token suffix, so building the pool raises ValueError
# naming the tokenizer instead of returning [12, 13].
def test_build_word_start_token_ids_raises_when_no_id_is_one_token() -> None:
    tokenizer = SplittingCustomTokenizer(split_ids=frozenset({12, 13}), word_start=False)

    with pytest.raises(ValueError, match="'fake/splitting' has no token id"):
        build_word_start_token_ids(tokenizer, np.array([12, 13]))


# valid ids [13, 14] with no word starts and a length-1 suffix: with the old full-vocab
# fallback the sampler draws 13 for seed 1, "13 x" counts 2 tokens and the loop raises
# ValueError after 20 attempts. The fallback pool is [14], so the suffix is [14].
def test_sample_suffix_ids_length_one_converges_with_fallback_pool() -> None:
    tokenizer = SplittingCustomTokenizer(word_start=False)
    generator = object.__new__(SharedPrefixDataGenerator)
    generator.rng = np.random.default_rng(1)
    generator.tokenizer = tokenizer
    generator.valid_token_ids = np.array([13, 14])
    generator.word_start_token_ids = build_word_start_token_ids(tokenizer, generator.valid_token_ids)

    ids = generator._sample_suffix_ids(1)

    assert ids == [14]
    assert tokenizer.count_tokens(tokenizer.get_tokenizer().decode(ids)) == 1


# Real bert-base-uncased tokenizer (#1096): no id decodes with leading whitespace, so the
# fallback applies. Id 2075 decodes to "##ing", which re-tokenizes to ["#", "#", "ing"]
# (three tokens) and must be left out, while 1996 ("the") stays.
def test_build_word_start_token_ids_bert_fallback_excludes_split_ids() -> None:
    tokenizer = CustomTokenizer(CustomTokenizerConfig(pretrained_model_name_or_path="bert-base-uncased"))
    valid_token_ids = np.array([1996, 2075], dtype=np.int64)

    pool = build_word_start_token_ids(tokenizer, valid_token_ids)

    assert pool.tolist() == [1996]


# Real bert-base-uncased tokenizer (#1096), whole vocab, length-1 suffix for seeds 0-9: the
# suffix is counted without special tokens, so one id converges to [<id>]. Counted with them,
# "the" is [CLS] the [SEP] (3 tokens) and the loop raises ValueError after 20 attempts.
@pytest.mark.parametrize("seed", range(10))
def test_sample_suffix_ids_length_one_converges_on_bert(seed: int) -> None:
    tokenizer = CustomTokenizer(CustomTokenizerConfig(pretrained_model_name_or_path="bert-base-uncased"))
    generator = object.__new__(SharedPrefixDataGenerator)
    generator.rng = np.random.default_rng(seed)
    generator.tokenizer = tokenizer
    _, _, generator.valid_token_ids = init_vocab_sampling(tokenizer)
    generator.word_start_token_ids = build_word_start_token_ids(tokenizer, generator.valid_token_ids)

    ids = generator._sample_suffix_ids(1)

    decoded = tokenizer.get_tokenizer().decode(ids, skip_special_tokens=True)
    assert isinstance(decoded, str)
    assert len(ids) == 1
    assert tokenizer.count_tokens(decoded, add_special_tokens=False) == 1


# Real bert-base-uncased tokenizer, id 1996 ("the") and target length 1: with
# add_special_tokens=False the text "the" counts 1 token and converges at once.
def test_converge_to_exact_length_text_counts_without_special_tokens() -> None:
    tokenizer = CustomTokenizer(CustomTokenizerConfig(pretrained_model_name_or_path="bert-base-uncased"))

    text, ids = converge_to_exact_length_text(
        tokenizer=tokenizer,
        target_len=1,
        initial_tokens=[1996],
        adjust_tokens_fn=lambda current, current_len, target_len: current,
        add_special_tokens=False,
    )

    assert (text, ids) == ("the", [1996])


# Same input with the default add_special_tokens=True: "the" counts 3 tokens
# ([CLS] the [SEP]), so target length 1 is never reached and the loop raises ValueError.
def test_converge_to_exact_length_text_counts_special_tokens_by_default() -> None:
    tokenizer = CustomTokenizer(CustomTokenizerConfig(pretrained_model_name_or_path="bert-base-uncased"))

    with pytest.raises(ValueError, match="got 3"):
        converge_to_exact_length_text(
            tokenizer=tokenizer,
            target_len=1,
            initial_tokens=[1996],
            adjust_tokens_fn=lambda current, current_len, target_len: current,
        )


# Real gpt2 tokenizer: the word-start candidates are re-tokenized in one batched call,
# never one count_tokens call per id, and the pool on the first 3000 ids matches the
# per-id round trip that build_word_start_token_ids used before.
def test_build_word_start_token_ids_gpt2_retokenizes_in_one_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer = CustomTokenizer(CustomTokenizerConfig(pretrained_model_name_or_path="gpt2"))
    hf_tokenizer = tokenizer.get_tokenizer()
    valid_token_ids = np.arange(3000, dtype=np.int64)
    expected: List[int] = []
    for tid in range(3000):
        decoded = hf_tokenizer.decode([tid], skip_special_tokens=True)
        if (
            isinstance(decoded, str)
            and decoded[:1].isspace()
            and tokenizer.count_tokens(decoded, add_special_tokens=False) == 1
        ):
            expected.append(tid)

    def fail_count_tokens(text: str, add_special_tokens: bool = True) -> int:
        raise AssertionError("count_tokens called per id")

    monkeypatch.setattr(tokenizer, "count_tokens", fail_count_tokens)
    pool = build_word_start_token_ids(tokenizer, valid_token_ids)

    assert pool.tolist() == expected
    assert len(expected) > 0


# Fake tokenizer: ids are counted one per token and decode to their number, except ids in
# `partial_ids`, which decode to "<id>\ufffd", like a gpt2 or Qwen id that holds only part
# of a multi-byte character. `decode_calls` counts the decode calls.
class PartialCharTokenizer(SplittingTokenizer):
    def __init__(self, partial_ids: frozenset[int]) -> None:
        super().__init__(split_ids=frozenset(), word_start=False)
        self.partial_ids = partial_ids
        self.decode_calls = 0

    def decode(self, tokens: list[int], **kwargs: object) -> str:
        self.decode_calls += 1
        return " ".join(f"{t}\ufffd" if t in self.partial_ids else str(t) for t in tokens)


class PartialCharCustomTokenizer(SplittingCustomTokenizer):
    def __init__(self, partial_ids: frozenset[int]) -> None:
        self.partial_char_tokenizer = PartialCharTokenizer(partial_ids)
        self.hf_tokenizer = self.partial_char_tokenizer


# Seed 0, valid ids 10..499, target_len=8, and the id first sampled for the last position marked
# as a partial character: before the fix the text is returned ending in U+FFFD. After it the
# text still counts 8 tokens, does not end in U+FFFD, and keeps the first 7 sampled ids. The
# tail is resampled on the first hit, so the tokenizer decodes twice, not three times.
def test_generate_random_exact_length_text_resamples_tail_ending_in_replacement_char() -> None:
    valid_token_ids = np.arange(10, 500)
    target_len = 8
    initial = random_token_ids(np.random.default_rng(0), valid_token_ids, target_len)
    tokenizer = PartialCharCustomTokenizer(frozenset({initial[-1]}) - frozenset(initial[:-1]))

    text, ids = generate_random_exact_length_text(np.random.default_rng(0), valid_token_ids, tokenizer, target_len)

    assert tokenizer.count_tokens(text) == target_len
    assert not text.endswith("\ufffd")
    assert ids[:-1] == initial[:-1]
    assert ids[-1] != initial[-1]
    assert tokenizer.partial_char_tokenizer.decode_calls == 2


# Valid ids [10, 11] that both decode to a partial character, target_len=3: no tail can end
# cleanly, so after 20 attempts the last text of exactly 3 tokens is returned (it ends in
# U+FFFD, as before the fix) instead of raising ValueError.
def test_generate_random_exact_length_text_returns_exact_length_when_every_tail_is_partial() -> None:
    tokenizer = PartialCharCustomTokenizer(frozenset({10, 11}))

    text, ids = generate_random_exact_length_text(np.random.default_rng(0), np.array([10, 11]), tokenizer, 3)

    assert tokenizer.count_tokens(text) == 3
    assert len(ids) == 3
    assert text.endswith("\ufffd")


# Shared-prefix suffix sampler, seed 0, target_len=8, the id first sampled for the last position
# marked as a partial character: the suffix still counts 8 tokens, its text does not end in
# U+FFFD, and the word-start first id is the one first drawn.
def test_sample_suffix_ids_resamples_tail_ending_in_replacement_char() -> None:
    valid_token_ids = np.arange(20, 500)
    word_start_token_ids = np.arange(10, 20)
    target_len = 8
    probe = np.random.default_rng(0)
    first_id = int(probe.choice(word_start_token_ids))
    initial = [first_id] + random_token_ids(probe, valid_token_ids, target_len - 1)
    tokenizer = PartialCharCustomTokenizer(frozenset({initial[-1]}) - frozenset(initial[:-1]))
    generator = object.__new__(SharedPrefixDataGenerator)
    generator.rng = np.random.default_rng(0)
    generator.tokenizer = tokenizer
    generator.valid_token_ids = valid_token_ids
    generator.word_start_token_ids = word_start_token_ids

    ids = generator._sample_suffix_ids(target_len)

    assert tokenizer.partial_char_tokenizer.decode_calls == 2
    text = tokenizer.get_tokenizer().decode(ids)
    assert tokenizer.count_tokens(text) == target_len
    assert not text.endswith("\ufffd")
    assert ids[:-1] == initial[:-1]


# Shared-prefix suffix sampler, seed 0, target_len=2, the second sampled id marked as a partial
# character: a two-id suffix still has a tail to resample, so the sampler does not give up. The
# suffix counts 2 tokens, keeps the word-start first id and does not end in U+FFFD, after two
# decodes.
def test_sample_suffix_ids_resamples_partial_tail_of_two_token_suffix() -> None:
    valid_token_ids = np.arange(20, 500)
    word_start_token_ids = np.arange(10, 20)
    probe = np.random.default_rng(0)
    first_id = int(probe.choice(word_start_token_ids))
    initial = [first_id] + random_token_ids(probe, valid_token_ids, 1)
    tokenizer = PartialCharCustomTokenizer(frozenset({initial[1]}))
    generator = object.__new__(SharedPrefixDataGenerator)
    generator.rng = np.random.default_rng(0)
    generator.tokenizer = tokenizer
    generator.valid_token_ids = valid_token_ids
    generator.word_start_token_ids = word_start_token_ids

    ids = generator._sample_suffix_ids(2)

    assert tokenizer.partial_char_tokenizer.decode_calls == 2
    text = tokenizer.get_tokenizer().decode(ids)
    assert tokenizer.count_tokens(text) == 2
    assert not text.endswith("\ufffd")
    assert ids[0] == first_id
    assert ids[1] != initial[1]


# Shared-prefix suffix sampler, seed 0, target_len=2, the second sampled id re-tokenizing to two
# tokens: the suffix counts 3, is trimmed to the word-start id alone (1 token, below the target)
# and must grow again. It returns two ids that count 2 tokens instead of raising ValueError.
def test_sample_suffix_ids_grows_again_after_trim_to_word_start_id() -> None:
    valid_token_ids = np.arange(20, 500)
    word_start_token_ids = np.arange(10, 20)
    probe = np.random.default_rng(0)
    first_id = int(probe.choice(word_start_token_ids))
    initial = [first_id] + random_token_ids(probe, valid_token_ids, 1)
    tokenizer = SplittingCustomTokenizer(split_ids=frozenset({initial[1]}))
    generator = object.__new__(SharedPrefixDataGenerator)
    generator.rng = np.random.default_rng(0)
    generator.tokenizer = tokenizer
    generator.valid_token_ids = valid_token_ids
    generator.word_start_token_ids = word_start_token_ids

    ids = generator._sample_suffix_ids(2)

    assert len(ids) == 2
    assert ids[0] == first_id
    assert ids[1] != initial[1]
    assert tokenizer.count_tokens(tokenizer.get_tokenizer().decode(ids)) == 2


# Real gpt2 tokenizer, target_len=16: before the fix seeds 70, 71, 150, 223, 279 and 336 give a
# prompt whose last id is part of a multi-byte character, so the text ends in U+FFFD. After it
# each prompt still counts 16 tokens and none ends in U+FFFD.
@pytest.mark.parametrize("seed", [70, 71, 150, 223, 279, 336])
def test_generate_random_exact_length_text_gpt2_does_not_end_in_replacement_char(seed: int) -> None:
    tokenizer = CustomTokenizer(CustomTokenizerConfig(pretrained_model_name_or_path="gpt2"))
    _, _, valid_token_ids = init_vocab_sampling(tokenizer)

    text, _ = generate_random_exact_length_text(np.random.default_rng(seed), valid_token_ids, tokenizer, 16)

    assert tokenizer.count_tokens(text) == 16
    assert not text.endswith("\ufffd")


# initial_tokens [10, 11] where 11 is a partial character, target_len=2, and a callback that
# returns None: the text "10 11\ufffd" is returned after one decode instead of 20, and the
# callback was called once with current_len == target_len.
def test_converge_to_exact_length_text_stops_when_callback_has_no_other_candidate() -> None:
    tokenizer = PartialCharCustomTokenizer(frozenset({11}))
    calls: List[tuple[int, int]] = []

    def adjust(current: List[int], current_len: int, target_len: int) -> None:
        calls.append((current_len, target_len))

    text, ids = converge_to_exact_length_text(
        tokenizer=tokenizer, target_len=2, initial_tokens=[10, 11], adjust_tokens_fn=adjust
    )

    assert text == "10 11\ufffd"
    assert ids == [10, 11]
    assert calls == [(2, 2)]
    assert tokenizer.partial_char_tokenizer.decode_calls == 1


# initial_tokens [10, 11, 12] with no partial character, target_len=3: the text has the right
# length and a clean tail, so it is returned without calling the callback at all.
def test_converge_to_exact_length_text_does_not_call_callback_for_clean_exact_text() -> None:
    tokenizer = PartialCharCustomTokenizer(frozenset())

    def adjust(current: List[int], current_len: int, target_len: int) -> List[int]:
        raise AssertionError("callback called for a clean text of the right length")

    text, ids = converge_to_exact_length_text(
        tokenizer=tokenizer, target_len=3, initial_tokens=[10, 11, 12], adjust_tokens_fn=adjust
    )

    assert text == "10 11 12"
    assert ids == [10, 11, 12]


# Length-1 suffix whose only word-start id (10) decodes to a partial character: the first id is
# never dropped, so there is no other candidate. The sampler returns [10] after one decode
# instead of repeating the same text 20 times.
def test_sample_suffix_ids_length_one_partial_word_start_returns_without_spinning() -> None:
    tokenizer = PartialCharCustomTokenizer(frozenset({10}))
    generator = object.__new__(SharedPrefixDataGenerator)
    generator.rng = np.random.default_rng(0)
    generator.tokenizer = tokenizer
    generator.valid_token_ids = np.arange(20, 500)
    generator.word_start_token_ids = np.array([10])

    ids = generator._sample_suffix_ids(1)

    assert ids == [10]
    assert tokenizer.partial_char_tokenizer.decode_calls == 1


# Corpus ids 10..29, target_len=4, and the last id of the first window marked as a partial
# character: the text "<a> <b> <c> <d>\ufffd" is not returned. The window moves one token
# along the corpus, so the partial id is third of four and the text ends in a whole id, after
# two decodes.
def test_synthetic_exact_length_text_moves_window_off_partial_character() -> None:
    corpus = list(range(10, 30))
    start = int(np.random.default_rng(0).integers(0, len(corpus) - 4))
    tokenizer = PartialCharCustomTokenizer(frozenset({corpus[start + 3]}))
    generator = object.__new__(SyntheticDataGenerator)
    generator.rng = np.random.default_rng(0)
    generator.tokenizer = tokenizer
    generator.token_ids = corpus

    text = generator._generate_exact_length_text(4)

    moved = corpus[start + 1 : start + 5]
    assert text == f"{moved[0]} {moved[1]} {moved[2]}\ufffd {moved[3]}"
    assert tokenizer.partial_char_tokenizer.decode_calls == 2


# Corpus ids [10, 11, 12, 13] with 13 a partial character and target_len=4: the window already
# ends at the last corpus token, so it cannot move. The text "10 11 12 13\ufffd" is returned
# after one decode instead of repeating the same slice 20 times.
def test_synthetic_exact_length_text_returns_when_window_cannot_move() -> None:
    tokenizer = PartialCharCustomTokenizer(frozenset({13}))
    generator = object.__new__(SyntheticDataGenerator)
    generator.rng = np.random.default_rng(0)
    generator.tokenizer = tokenizer
    generator.token_ids = [10, 11, 12, 13]

    text = generator._generate_exact_length_text(4)

    assert text == "10 11 12 13\ufffd"
    assert tokenizer.partial_char_tokenizer.decode_calls == 1
