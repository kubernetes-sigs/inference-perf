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
import logging
from itertools import islice
from typing import Any, Iterator
from unittest.mock import patch

import pytest

from inference_perf.apis import (
    ChatCompletionAPIData,
    CompletionAPIData,
    EmbeddingsAPIData,
    VLLMBatchChatAPIData,
    VLLMGenerativeScoringAPIData,
    LazyLoadInferenceAPIData,
    OllamaChatAPIData,
    OllamaGenerateAPIData,
    PoolingAPIData,
    RerankAPIData,
    ResponsesAPIData,
    SGLangGenerateAPIData,
    TGIGenerateAPIData,
)
from inference_perf.config import (
    APIConfig,
    APIType,
    DataConfig,
    Distribution,
    DataGenType,
    DistributionType,
    EmbeddingsConfig,
    VLLMBatchChatConfig,
    VLLMGenerativeScoringConfig,
    RerankConfig,
)
from inference_perf.datagen.synthetic import synthetic_datagen
from inference_perf.datagen.synthetic.synthetic_datagen import SyntheticDataGenerator
from inference_perf.utils.custom_tokenizer import CustomTokenizer


class DummyTokenizer:
    vocab_size = 1000
    all_special_ids = [1, 2, 3]

    def encode(self, text: str) -> list[int]:
        try:
            return [int(t) for t in text.split()]
        except ValueError:
            return [4, 5, 6] * 10

    def decode(self, tokens: list[int], **kwargs: Any) -> str:
        return " ".join(str(t) for t in tokens)


class DummyCustomTokenizer(CustomTokenizer):
    def __init__(self) -> None:
        pass

    def get_tokenizer(self) -> Any:
        return DummyTokenizer()

    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())


def test_synthetic_datagen_yields_string() -> None:
    api_config = APIConfig(type=APIType.Completion)
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )
    tokenizer = DummyCustomTokenizer()

    generator = SyntheticDataGenerator(api_config, data_config, tokenizer)

    # SyntheticDataGenerator uses LazyLoadDataMixin
    data_gen = generator.get_data()
    lazy_data = next(data_gen)
    assert isinstance(lazy_data, LazyLoadInferenceAPIData)

    real_data = generator.load_lazy_data(lazy_data)
    assert isinstance(real_data, CompletionAPIData)

    assert isinstance(real_data.prompt, str)
    assert len(real_data.prompt) > 0


def test_synthetic_datagen_logs_progress_on_interval(caplog: Any) -> None:
    """Materializing prompts should emit a heartbeat log line at the configured interval."""
    api_config = APIConfig(type=APIType.Completion)
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=20),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=20),
    )
    generator = SyntheticDataGenerator(api_config, data_config, DummyCustomTokenizer())

    # Drive time forward by the configured interval on every materialization
    # so every call crosses the heartbeat boundary.
    fake_time: Iterator[float] = iter((i * synthetic_datagen._PROGRESS_LOG_INTERVAL_SEC for i in range(1, 100)))

    caplog.set_level(logging.INFO, logger=synthetic_datagen.__name__)
    with patch("inference_perf.datagen.synthetic.synthetic_datagen.time.monotonic", side_effect=lambda: next(fake_time)):
        for i in range(3):
            generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=i))

    progress_messages = [r.message for r in caplog.records if "Synthetic datagen progress" in r.message]
    assert len(progress_messages) == 3
    assert "materialized 3 prompts" in progress_messages[-1]


def test_synthetic_datagen_skips_progress_log_within_interval() -> None:
    """Sub-interval materializations should only log once."""
    api_config = APIConfig(type=APIType.Completion)
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=20),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=20),
    )
    generator = SyntheticDataGenerator(api_config, data_config, DummyCustomTokenizer())

    base_time = 1_000_000.0
    fake_time = iter([base_time, base_time + 0.1, base_time + 0.2, base_time + 0.3])

    with (
        patch.object(synthetic_datagen, "logger") as mock_logger,
        patch("inference_perf.datagen.synthetic.synthetic_datagen.time.monotonic", side_effect=lambda: next(fake_time)),
    ):
        for i in range(4):
            generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=i))

    # First call sets the baseline timestamp and logs; subsequent sub-interval
    # calls should be silent.
    assert mock_logger.info.call_count == 1


def test_synthetic_datagen_distribution_types() -> None:
    api_config = APIConfig(type=APIType.Completion)
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(
            type=DistributionType.FIXED,
            min=10,
            max=20,
            mean=15,
            std_dev=2,
            total_count=5,
        ),
        output_distribution=Distribution(
            type=DistributionType.FIXED,
            min=5,
            max=10,
            mean=7,
            std_dev=1,
            total_count=5,
        ),
    )
    tokenizer = DummyCustomTokenizer()

    generator = SyntheticDataGenerator(api_config, data_config, tokenizer)

    # With FIXED type, all generated lengths must be exactly equal to the mean
    assert len(generator.input_lengths) == 5
    for length in generator.input_lengths:
        assert length == 15

    assert len(generator.output_lengths) == 5
    for length in generator.output_lengths:
        assert length == 7


def test_synthetic_datagen_embeddings_batches_without_output_distribution() -> None:
    # Embeddings generate no output, so no output_distribution is needed. Each
    # request carries batch_size inputs, each with its own sampled length.
    api_config = APIConfig(type=APIType.Embeddings, embeddings=EmbeddingsConfig(batch_size=4))
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
    )
    tokenizer = DummyCustomTokenizer()

    generator = SyntheticDataGenerator(api_config, data_config, tokenizer)

    assert len(generator.input_lengths) == 5 * 4
    data = generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=1))
    assert isinstance(data, EmbeddingsAPIData)
    assert isinstance(data.input, list)
    assert [tokenizer.count_tokens(text) for text in data.input] == list(generator.input_lengths[4:8])


def test_synthetic_datagen_rerank_batches_without_output_distribution() -> None:
    # Rerank generates no output, so no output_distribution is needed. Each
    # request carries one query plus document_count documents, each with its
    # own sampled length: 1 + document_count lengths per request.
    api_config = APIConfig(type=APIType.Rerank, rerank=RerankConfig(document_count=3))
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
    )
    tokenizer = DummyCustomTokenizer()

    generator = SyntheticDataGenerator(api_config, data_config, tokenizer)

    assert len(generator.input_lengths) == 5 * 4
    data = generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=1))
    assert isinstance(data, RerankAPIData)
    assert tokenizer.count_tokens(data.query) == generator.input_lengths[4]
    assert [tokenizer.count_tokens(doc) for doc in data.documents] == list(generator.input_lengths[5:8])


# Two requests of three conversations draw six inputs and two shared output budgets.
# Request index 3 wraps to the second group of three, with the second cap.
def test_synthetic_batch_chat_draws_lengths_per_conversation_and_budget_per_request() -> None:
    api = APIConfig(type=APIType.VLLMBatchChat, vllm_batch_chat=VLLMBatchChatConfig(batch_size=3))
    data = DataConfig(type=DataGenType.Synthetic, input_distribution="5", output_distribution="4")
    tokenizer = DummyCustomTokenizer()
    generator = SyntheticDataGenerator(api, data, tokenizer, total_count=2)
    assert len(generator.input_lengths) == 6
    assert len(generator.output_lengths) == 2
    generator.input_lengths[:] = [1, 2, 3, 4, 5, 6]
    generator.output_lengths[:] = [7, 8]
    batch = generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=3))

    assert isinstance(batch, VLLMBatchChatAPIData)
    assert batch.max_tokens == 8
    assert len(batch.conversations) == 3
    for conversation, length in zip(batch.conversations, [4, 5, 6], strict=True):
        (message,) = conversation
        assert message.role == "user"
        assert isinstance(message.content, str)
        assert tokenizer.count_tokens(message.content) == length


# Fixed output lengths of 0 and -1 fail at startup before a zero cap can select the client's default.
@pytest.mark.parametrize("length", [0, -1])
def test_synthetic_batch_chat_rejects_nonpositive_output_lengths(length: int) -> None:
    data = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution="5",
        output_distribution=Distribution(type=DistributionType.FIXED, mean=length),
    )
    error = rf"Minimum output length \({length}\) must be at least 1 with api\.type: vllm_batch_chat"
    with pytest.raises(ValueError, match=error):
        SyntheticDataGenerator(APIConfig(type=APIType.VLLMBatchChat), data, DummyCustomTokenizer(), total_count=2)


# The minimum valid cap of 1 reaches both conversations unchanged even when the client defaults to 30.
async def test_synthetic_batch_chat_preserves_one_token_cap() -> None:
    api = APIConfig(type=APIType.VLLMBatchChat)
    data = DataConfig(type=DataGenType.Synthetic, input_distribution="5", output_distribution="1")
    generator = SyntheticDataGenerator(api, data, DummyCustomTokenizer(), total_count=1)
    batch = generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=0))
    assert isinstance(batch, VLLMBatchChatAPIData)
    body = await batch.to_request_body("model", max_tokens=30, ignore_eos=True, streaming=False)
    assert body["max_tokens"] == 1


# api.type vllm_generative_scoring with 3 items, no output_distribution -> accepted, as scoring generates no text.
# Each request carries one query plus 3 items, each with its own sampled length: 4 lengths per request.
def test_synthetic_datagen_generative_scoring_without_output_distribution() -> None:
    api_config = APIConfig(
        type=APIType.VLLMGenerativeScoring,
        vllm_generative_scoring=VLLMGenerativeScoringConfig(item_count=3, label_token_ids=[7]),
    )
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
    )
    tokenizer = DummyCustomTokenizer()

    generator = SyntheticDataGenerator(api_config, data_config, tokenizer)

    assert len(generator.input_lengths) == 5 * 4
    data = generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=1))
    assert isinstance(data, VLLMGenerativeScoringAPIData)
    assert tokenizer.count_tokens(data.query) == generator.input_lengths[4]
    assert [tokenizer.count_tokens(item) for item in data.items] == list(generator.input_lengths[5:8])
    assert data.label_token_ids == [7]


# A tokenizer that adds one BOS token when asked for special tokens, as Gemma, Llama and OPT do.
class BOSCustomTokenizer(DummyCustomTokenizer):
    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split()) + int(add_special_tokens)


# With that tokenizer and fixed 5-token lengths, 2 items per request -> the query is 5 tokens with the BOS and each
# item 5 tokens without it, as vLLM tokenizes them; an item of 1 token converges to one word.
def test_synthetic_datagen_generative_scoring_sizes_items_without_special_tokens() -> None:
    api_config = APIConfig(
        type=APIType.VLLMGenerativeScoring,
        vllm_generative_scoring=VLLMGenerativeScoringConfig(item_count=2, label_token_ids=[7]),
    )
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(type=DistributionType.FIXED, min=5, max=5, mean=5, std_dev=0, total_count=2),
    )
    tokenizer = BOSCustomTokenizer()
    generator = SyntheticDataGenerator(api_config, data_config, tokenizer)

    data = generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=0))

    assert isinstance(data, VLLMGenerativeScoringAPIData)
    assert tokenizer.count_tokens(data.query) == 5
    assert [tokenizer.count_tokens(item, add_special_tokens=False) for item in data.items] == [5, 5]
    assert (
        tokenizer.count_tokens(generator._generate_exact_length_text(1, add_special_tokens=False), add_special_tokens=False)
        == 1
    )


# An unvalidated api config of type vllm_generative_scoring without its options -> one item per request, so building
# a request fails on the missing label_token_ids, not on an empty item list.
def test_synthetic_datagen_generative_scoring_without_options_names_label_token_ids() -> None:
    api_config = APIConfig.model_construct(type=APIType.VLLMGenerativeScoring)
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(type=DistributionType.FIXED, min=5, max=5, mean=5, std_dev=0, total_count=2),
    )
    generator = SyntheticDataGenerator(api_config, data_config, DummyCustomTokenizer())

    with pytest.raises(ValueError, match="label_token_ids is required"):
        generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=0))


# api.type pooling with fixed 15-token inputs and no output_distribution -> accepted, as pooling generates
# nothing; each /pooling request carries one 15-token input.
def test_synthetic_datagen_pooling_without_output_distribution() -> None:
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(type=DistributionType.FIXED, min=10, max=20, mean=15, std_dev=2, total_count=3),
    )
    tokenizer = DummyCustomTokenizer()
    generator = SyntheticDataGenerator(APIConfig(type=APIType.Pooling), data_config, tokenizer)

    data = generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=2))

    assert isinstance(data, PoolingAPIData)
    assert tokenizer.count_tokens(data.input) == 15


def test_synthetic_datagen_rerank_default_document_count() -> None:
    api_config = APIConfig(type=APIType.Rerank)
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
    )
    generator = SyntheticDataGenerator(api_config, data_config, DummyCustomTokenizer())

    # Default document_count is 10, so each request samples 1 + 10 = 11 lengths.
    assert len(generator.input_lengths) == 5 * 11
    data = generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=0))
    assert isinstance(data, RerankAPIData)
    assert len(data.documents) == 10


def test_synthetic_datagen_completion_still_requires_output_distribution() -> None:
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
    )
    with pytest.raises(ValueError, match="IODistribution and tokenizer are required"):
        SyntheticDataGenerator(APIConfig(type=APIType.Completion), data_config, DummyCustomTokenizer())


# Fixed 15-token inputs and 7-token outputs with api.type sglang_generate -> a /generate request whose
# prompt is 15 tokens and whose max_tokens is 7.
def test_synthetic_datagen_sglang_generate() -> None:
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(type=DistributionType.FIXED, min=10, max=20, mean=15, std_dev=2, total_count=3),
        output_distribution=Distribution(type=DistributionType.FIXED, min=5, max=10, mean=7, std_dev=1, total_count=3),
    )
    tokenizer = DummyCustomTokenizer()
    generator = SyntheticDataGenerator(APIConfig(type=APIType.SGLangGenerate), data_config, tokenizer)

    data = generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=2))

    assert isinstance(data, SGLangGenerateAPIData)
    assert tokenizer.count_tokens(data.prompt) == 15
    assert data.max_tokens == 7


# Fixed 15-token inputs and 7-token outputs with api.type tgi_generate -> a TGI /generate request whose
# prompt is 15 tokens and whose max_tokens is 7.
def test_synthetic_datagen_tgi_generate() -> None:
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(type=DistributionType.FIXED, min=10, max=20, mean=15, std_dev=2, total_count=3),
        output_distribution=Distribution(type=DistributionType.FIXED, min=5, max=10, mean=7, std_dev=1, total_count=3),
    )
    tokenizer = DummyCustomTokenizer()
    generator = SyntheticDataGenerator(APIConfig(type=APIType.TGIGenerate), data_config, tokenizer)

    data = generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=2))

    assert isinstance(data, TGIGenerateAPIData)
    assert tokenizer.count_tokens(data.prompt) == 15
    assert data.max_tokens == 7


# api.type tgi_generate with an input length of 0 -> refused at startup (TGI rejects an empty `inputs`);
# a minimum of 1 -> accepted.
def test_synthetic_datagen_tgi_generate_refuses_empty_inputs() -> None:
    output_distribution = Distribution(type=DistributionType.FIXED, min=5, max=10, mean=7, std_dev=1, total_count=3)
    zero = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(type=DistributionType.FIXED, min=0, max=0, mean=0, std_dev=0, total_count=3),
        output_distribution=output_distribution,
    )
    with pytest.raises(ValueError, match=r"Minimum input length \(0\) must be at least 1 with api.type: tgi_generate"):
        SyntheticDataGenerator(APIConfig(type=APIType.TGIGenerate), zero, DummyCustomTokenizer())

    one = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(type=DistributionType.FIXED, min=1, max=1, mean=1, std_dev=0, total_count=3),
        output_distribution=output_distribution,
    )
    assert SyntheticDataGenerator(APIConfig(type=APIType.TGIGenerate), one, DummyCustomTokenizer()).input_lengths.min() == 1


# api.type sglang_generate with no output_distribution -> rejected, as for completions: /generate generates.
def test_synthetic_datagen_sglang_generate_requires_output_distribution() -> None:
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=3),
    )

    with pytest.raises(ValueError, match="IODistribution and tokenizer are required"):
        SyntheticDataGenerator(APIConfig(type=APIType.SGLangGenerate), data_config, DummyCustomTokenizer())


# api.type chat with five synthetic prompts -> get_data() yields lazy requests
# that materialize into valid /v1/chat/completions wire payloads.
async def test_synthetic_datagen_chat_yields_chat_completion_data() -> None:
    api_config = APIConfig(type=APIType.Chat)
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )
    tokenizer = DummyCustomTokenizer()
    generator = SyntheticDataGenerator(api_config, data_config, tokenizer)

    assert APIType.Chat in generator.get_supported_apis()
    assert generator._materialized_count == 0

    for i, lazy_data in enumerate(islice(generator.get_data(), 5)):
        assert isinstance(lazy_data, LazyLoadInferenceAPIData)
        data = generator.load_lazy_data(lazy_data)

        assert isinstance(data, ChatCompletionAPIData)
        assert data.get_route() == "/v1/chat/completions"
        assert len(data.messages) == 1
        assert data.messages[0].role == "user"
        assert isinstance(data.messages[0].content, str)
        assert tokenizer.count_tokens(data.messages[0].content) == generator.input_lengths[i]
        assert data.max_tokens == generator.output_lengths[i]

        body = await data.to_request_body(
            effective_model_name="m",
            max_tokens=999,
            ignore_eos=False,
            streaming=False,
        )
        assert body["messages"] == [{"role": "user", "content": data.messages[0].content}]
        assert body["max_tokens"] == generator.output_lengths[i]

    assert generator._materialized_count == 5


# api.type chat generates output, so omitting output_distribution -> constructor
# rejects the configuration just like Completion and SGLangGenerate.
def test_synthetic_datagen_chat_requires_output_distribution() -> None:
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
    )

    with pytest.raises(ValueError, match="IODistribution and tokenizer are required"):
        SyntheticDataGenerator(
            APIConfig(type=APIType.Chat),
            data_config,
            DummyCustomTokenizer(),
        )


# Fixed 15-token inputs and 7-token outputs with api.type ollama_generate -> an /api/generate request whose
# prompt is 15 tokens and whose max_tokens is 7.
def test_synthetic_datagen_ollama_generate() -> None:
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(type=DistributionType.FIXED, min=10, max=20, mean=15, std_dev=2, total_count=3),
        output_distribution=Distribution(type=DistributionType.FIXED, min=5, max=10, mean=7, std_dev=1, total_count=3),
    )
    tokenizer = DummyCustomTokenizer()
    generator = SyntheticDataGenerator(APIConfig(type=APIType.OllamaGenerate), data_config, tokenizer)

    data = generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=2))

    assert isinstance(data, OllamaGenerateAPIData)
    assert tokenizer.count_tokens(data.prompt) == 15
    assert data.max_tokens == 7


# The same distributions with api.type ollama_chat -> an /api/chat request with one 15-token user message
# and max_tokens 7.
def test_synthetic_datagen_ollama_chat() -> None:
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(type=DistributionType.FIXED, min=10, max=20, mean=15, std_dev=2, total_count=3),
        output_distribution=Distribution(type=DistributionType.FIXED, min=5, max=10, mean=7, std_dev=1, total_count=3),
    )
    tokenizer = DummyCustomTokenizer()
    generator = SyntheticDataGenerator(APIConfig(type=APIType.OllamaChat), data_config, tokenizer)

    data = generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=2))

    assert isinstance(data, OllamaChatAPIData)
    assert len(data.messages) == 1 and data.messages[0].role == "user"
    assert isinstance(data.messages[0].content, str) and tokenizer.count_tokens(data.messages[0].content) == 15
    assert data.max_tokens == 7


# api.type responses with five synthetic prompts -> get_data() yields lazy requests
# that materialize into /v1/responses payloads with the sampled output budget.
async def test_synthetic_datagen_responses_yields_responses_data() -> None:
    api_config = APIConfig(type=APIType.Responses)
    data_config = DataConfig(
        type=DataGenType.Synthetic,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )
    tokenizer = DummyCustomTokenizer()
    generator = SyntheticDataGenerator(api_config, data_config, tokenizer)

    assert APIType.Responses in generator.get_supported_apis()

    for i, lazy_data in enumerate(islice(generator.get_data(), 5)):
        assert isinstance(lazy_data, LazyLoadInferenceAPIData)
        data = generator.load_lazy_data(lazy_data)

        assert isinstance(data, ResponsesAPIData)
        assert isinstance(data.messages[0].content, str)
        assert tokenizer.count_tokens(data.messages[0].content) == generator.input_lengths[i]

        body = await data.to_request_body(
            effective_model_name="m",
            max_tokens=999,
            ignore_eos=False,
            streaming=False,
        )
        assert body["input"] == [{"type": "message", "role": "user", "content": data.messages[0].content}]
        assert body["max_output_tokens"] == generator.output_lengths[i]
        assert body["store"] is False

    assert generator._materialized_count == 5
