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
"""Datagens sampling their lengths from expression-string config values."""

from collections.abc import Iterable
from unittest.mock import MagicMock

import numpy as np
import pytest

from inference_perf.apis import (
    ChatCompletionAPIData,
    EmbeddingsAPIData,
    LazyLoadInferenceAPIData,
    RerankAPIData,
)
from inference_perf.config import (
    APIConfig,
    APIType,
    DataConfig,
    DataGenType,
    Distribution,
    EmbeddingsConfig,
    RerankConfig,
    SharedPrefix,
)
from inference_perf.datagen.datagen_utils import effective_sample_count, pregenerate_lengths
from inference_perf.datagen.synthetic.random_datagen import RandomDataGenerator
from inference_perf.datagen.synthetic.shared_prefix_datagen import SharedPrefixDataGenerator
from inference_perf.datagen.synthetic.synthetic_datagen import SyntheticDataGenerator
from inference_perf.utils.custom_tokenizer import CustomTokenizer
from transformers import PreTrainedTokenizerBase


# Numbers in, numbers out: "7 8" encodes to [7, 8] and [7, 8] decodes to "7 8". Other
# text encodes to [4, 5, 6] repeated 10 times. Subclasses the HF base so it types as one.
class DummyTokenizer(PreTrainedTokenizerBase):
    vocab_size = 1000
    all_special_ids = [1, 2, 3]

    def __init__(self) -> None:
        pass

    def encode(self, text: object, *args: object, **kwargs: object) -> list[int]:
        try:
            return [int(t) for t in str(text).split()]
        except ValueError:
            return [4, 5, 6] * 10

    def decode(self, token_ids: object, *args: object, **kwargs: object) -> str:
        assert isinstance(token_ids, Iterable)
        return " ".join(str(t) for t in token_ids)


# A CustomTokenizer over DummyTokenizer that counts whitespace-separated words: "a b c" -> 3.
class DummyCustomTokenizer(CustomTokenizer):
    def __init__(self) -> None:
        pass

    def get_tokenizer(self) -> DummyTokenizer:
        return DummyTokenizer()

    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())


def _expression_data_config(gen_type: DataGenType) -> DataConfig:
    # Uniform supports keep the expected value ranges checkable: input lengths
    # land in [10, 20] and output lengths in [5, 10].
    return DataConfig(
        type=gen_type,
        input_distribution="floor(Uniform(10, 20))",
        output_distribution="floor(Uniform(5, 10))",
    )


class TestSyntheticDatagenExpressionLengths:
    # A synthetic datagen with expression-string IO fields and total_count=7
    # pre-generates 7 input lengths in [10, 20] and 7 output lengths in [5, 10].
    def test_pregenerates_lengths_from_expressions(self) -> None:
        generator = SyntheticDataGenerator(
            APIConfig(type=APIType.Completion),
            _expression_data_config(DataGenType.Synthetic),
            DummyCustomTokenizer(),
            seed=42,
            total_count=7,
        )
        assert len(generator.input_lengths) == 7
        assert all(10 <= v <= 20 for v in generator.input_lengths)
        assert len(generator.output_lengths) == 7
        assert all(5 <= v <= 10 for v in generator.output_lengths)

    # An expression string has no total_count attribute to fall back on, so
    # constructing without the run-derived count raises the existing error.
    def test_expression_without_total_count_raises(self) -> None:
        with pytest.raises(ValueError, match="total_count"):
            SyntheticDataGenerator(
                APIConfig(type=APIType.Completion),
                _expression_data_config(DataGenType.Synthetic),
                DummyCustomTokenizer(),
                seed=42,
            )

    # Same seed, same pre-generated arrays: the expression path keeps the
    # datagen deterministic under base_seed.
    def test_expression_lengths_reproducible(self) -> None:
        def build() -> SyntheticDataGenerator:
            return SyntheticDataGenerator(
                APIConfig(type=APIType.Completion),
                _expression_data_config(DataGenType.Synthetic),
                DummyCustomTokenizer(),
                seed=42,
                total_count=20,
            )

        assert build().input_lengths.tolist() == build().input_lengths.tolist()


class TestRandomDatagenExpressionLengths:
    # The random datagen accepts the same expression-string IO fields: 5
    # input lengths in [10, 20] and 5 output lengths in [5, 10].
    def test_pregenerates_lengths_from_expressions(self) -> None:
        generator = RandomDataGenerator(
            APIConfig(type=APIType.Completion),
            _expression_data_config(DataGenType.Random),
            DummyCustomTokenizer(),
            seed=42,
            total_count=5,
        )
        assert len(generator.input_lengths) == 5
        assert all(10 <= v <= 20 for v in generator.input_lengths)
        assert len(generator.output_lengths) == 5
        assert all(5 <= v <= 10 for v in generator.output_lengths)


def _make_mock_tokenizer(vocab_size: int = 1000) -> MagicMock:
    # Mirrors the shared-prefix datagen tests: decode produces "text_<n>"
    # placeholders and count_tokens reads the token count back out of them.
    mock_tokenizer = MagicMock()
    hf_tok = MagicMock()
    hf_tok.vocab_size = vocab_size
    hf_tok.decode = MagicMock(side_effect=lambda ids, **kw: f"text_{len(ids)}")
    hf_tok.batch_decode = MagicMock(side_effect=lambda batch, **kw: [f"text_{len(ids)}" for ids in batch])
    mock_tokenizer.get_tokenizer.return_value = hf_tok

    def count_tokens(text: str, add_special_tokens: bool = True) -> int:
        parts = text.split()
        total = 0
        for p in parts:
            if p.startswith("text_"):
                total += int(p[5:])
            else:
                total += 1
        return total

    mock_tokenizer.count_tokens.side_effect = count_tokens
    return mock_tokenizer


class TestSharedPrefixExpressionLengths:
    # question_len and output_len as expression strings: every sampled
    # question length lands in Uniform(5, 15)'s support [5, 15] and every
    # output length in [20, 30], across all groups.
    def test_samples_lengths_from_expressions(self) -> None:
        sp = SharedPrefix(
            num_groups=3,
            num_prompts_per_group=4,
            question_len="floor(Uniform(5, 15))",
            output_len="floor(Uniform(20, 30))",
            seed=42,
        )
        generator = SharedPrefixDataGenerator(
            APIConfig(type=APIType.Completion),
            DataConfig(type=DataGenType.SharedPrefix, shared_prefix=sp),
            _make_mock_tokenizer(),
        )
        assert len(generator.question_len_list_per_group) == 3
        for group in generator.question_len_list_per_group:
            assert len(group) == 4
            assert all(5 <= v <= 15 for v in group)
        for group in generator.output_len_list_per_group:
            assert all(20 <= v <= 30 for v in group)

    # Same seed, same prompts: the expression path keeps shared-prefix
    # generation deterministic.
    def test_expression_lengths_reproducible(self) -> None:
        def build() -> SharedPrefixDataGenerator:
            sp = SharedPrefix(num_groups=2, num_prompts_per_group=3, question_len="floor(Uniform(5, 15))", seed=7)
            return SharedPrefixDataGenerator(
                APIConfig(type=APIType.Completion),
                DataConfig(type=DataGenType.SharedPrefix, shared_prefix=sp),
                _make_mock_tokenizer(),
            )

        assert build().prompts == build().prompts


# effective_sample_count picks the larger of run_count and distribution.total_count in both orderings,
# and rejects when neither is provided.
def test_effective_sample_count_picks_larger_floor() -> None:
    dist_small = Distribution(min=10, max=100, mean=50, std_dev=10, total_count=5)
    dist_large = Distribution(min=10, max=100, mean=50, std_dev=10, total_count=50)
    dist_none = Distribution(min=10, max=100, mean=50, std_dev=10, total_count=None)
    assert effective_sample_count(20, dist_small) == 20
    assert effective_sample_count(20, dist_large) == 50
    assert effective_sample_count(None, dist_small) == 5
    assert effective_sample_count(20, dist_none) == 20
    with pytest.raises(ValueError, match="total_count"):
        effective_sample_count(None, dist_none)


# pregenerate_lengths scales expression counts by per_request (e.g. embeddings batch size 3 -> 4*3=12 values).
def test_pregenerate_lengths_expression_respects_per_request() -> None:
    lengths = pregenerate_lengths("floor(Uniform(10, 20))", run_count=4, rng=np.random.default_rng(1), per_request=3)
    assert len(lengths) == 12
    assert all(10 <= int(v) <= 20 for v in lengths)


# load_lazy_data wraps data_index cleanly past total_count so sweep stages that exceed the initial
# pre-generated pool do not fail with IndexError.
def test_synthetic_and_random_wrap_data_index_past_total_count() -> None:
    syn = SyntheticDataGenerator(
        APIConfig(type=APIType.Completion),
        _expression_data_config(DataGenType.Synthetic),
        DummyCustomTokenizer(),
        seed=42,
        total_count=3,
    )
    rnd = RandomDataGenerator(
        APIConfig(type=APIType.Completion),
        _expression_data_config(DataGenType.Random),
        DummyCustomTokenizer(),
        seed=42,
        total_count=3,
    )
    assert syn.load_lazy_data(LazyLoadInferenceAPIData(data_index=5)) is not None
    assert rnd.load_lazy_data(LazyLoadInferenceAPIData(data_index=5)) is not None


# SyntheticDataGenerator handles Embeddings (batch_size=3) and Rerank (document_count=2) with an
# expression input_distribution, no output_distribution, and data_index wrapping past total_count.
def test_synthetic_embeddings_and_rerank_expressions_wrap_batches() -> None:
    emb_cfg = DataConfig(type=DataGenType.Synthetic, input_distribution="floor(Uniform(10, 20))")
    emb = SyntheticDataGenerator(
        APIConfig(type=APIType.Embeddings, embeddings=EmbeddingsConfig(batch_size=3)),
        emb_cfg,
        DummyCustomTokenizer(),
        seed=42,
        total_count=2,
    )
    assert len(emb.input_lengths) == 6
    assert len(emb.output_lengths) == 0
    emb_item = emb.load_lazy_data(LazyLoadInferenceAPIData(data_index=5))
    assert isinstance(emb_item, EmbeddingsAPIData)
    assert isinstance(emb_item.input, list) and len(emb_item.input) == 3

    rerank_cfg = DataConfig(type=DataGenType.Synthetic, input_distribution="floor(Uniform(10, 20))")
    rerank = SyntheticDataGenerator(
        APIConfig(type=APIType.Rerank, rerank=RerankConfig(document_count=2)),
        rerank_cfg,
        DummyCustomTokenizer(),
        seed=42,
        total_count=2,
    )
    assert len(rerank.input_lengths) == 6
    assert len(rerank.output_lengths) == 0
    rerank_item = rerank.load_lazy_data(LazyLoadInferenceAPIData(data_index=5))
    assert isinstance(rerank_item, RerankAPIData)
    assert len(rerank_item.documents) == 2


# RandomDataGenerator supports Chat API with expression IO lengths and wraps data_index cleanly.
def test_random_chat_api_with_expressions_and_wrap() -> None:
    rnd = RandomDataGenerator(
        APIConfig(type=APIType.Chat),
        _expression_data_config(DataGenType.Random),
        DummyCustomTokenizer(),
        seed=42,
        total_count=3,
    )
    item = rnd.load_lazy_data(LazyLoadInferenceAPIData(data_index=5))
    assert isinstance(item, ChatCompletionAPIData)
    assert item.max_tokens is not None and 5 <= item.max_tokens <= 10


# SharedPrefixDataGenerator accepts system_prompt_len expressions that evaluate to 0
# (both constant '0' and a random expression over [0, 3]) without failing prompt construction.
@pytest.mark.parametrize("system_prompt_len", ["0", "floor(Uniform(0, 4))"])
def test_shared_prefix_system_prompt_len_expression_allows_zero(system_prompt_len: str) -> None:
    sp = SharedPrefix(
        num_groups=4,
        num_prompts_per_group=2,
        system_prompt_len=system_prompt_len,
        question_len="floor(Uniform(5, 10))",
        output_len="floor(Uniform(5, 10))",
        seed=42,
    )
    gen = SharedPrefixDataGenerator(
        APIConfig(type=APIType.Completion),
        DataConfig(type=DataGenType.SharedPrefix, shared_prefix=sp),
        _make_mock_tokenizer(),
    )
    assert len(gen.system_prompt_lens_per_group) == 4
    assert all(0 <= length <= 3 for length in gen.system_prompt_lens_per_group)
    assert len(gen.prompts) == 8
