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

from itertools import islice
from pathlib import Path

import numpy as np
import pytest

from inference_perf.apis import (
    ChatCompletionAPIData,
    CompletionAPIData,
    LazyLoadInferenceAPIData,
    ResponsesAPIData,
    VLLMGenerateAPIData,
)
from inference_perf.config import APIConfig, APIType, DataConfig, Distribution, DataGenType, DistributionType
from inference_perf.datagen.synthetic.random_datagen import RandomDataGenerator
from inference_perf.utils.custom_tokenizer import CustomTokenizer
from typing import Any


class DummyTokenizer:
    vocab_size = 1000
    all_special_ids = [1, 2, 3]

    def encode(self, text: str) -> list[int]:
        try:
            return [int(t) for t in text.split()]
        except ValueError:
            return [4, 5, 6]

    def decode(self, tokens: list[int], **kwargs: Any) -> str:
        return " ".join(str(t) for t in tokens)


class DummyCustomTokenizer(CustomTokenizer):
    def __init__(self) -> None:
        pass

    def get_tokenizer(self) -> Any:
        return DummyTokenizer()

    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())


def test_random_datagen_yields_string() -> None:
    api_config = APIConfig(type=APIType.Completion, streaming=True)
    data_config = DataConfig(
        type=DataGenType.Random,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )
    tokenizer = DummyCustomTokenizer()

    generator = RandomDataGenerator(api_config, data_config, tokenizer)

    # RandomDataGenerator uses LazyLoadDataMixin, so get_data() yields LazyLoadInferenceAPIData
    data_gen = generator.get_data()
    lazy_data = next(data_gen)
    assert isinstance(lazy_data, LazyLoadInferenceAPIData)

    # Load the real data
    real_data = generator.load_lazy_data(lazy_data)
    assert isinstance(real_data, CompletionAPIData)

    # Verify prompt is str
    assert isinstance(real_data.prompt, str)
    assert len(real_data.prompt) > 0


def test_worker_rng_uniqueness_per_worker() -> None:
    """Workers must produce different content even when all input lengths are identical (std_dev=0)."""
    api_config = APIConfig(type=APIType.Completion, streaming=True)
    data_config = DataConfig(
        type=DataGenType.Random,
        input_distribution=Distribution(min=10, max=10, mean=10, std_dev=0.0, total_count=5),
        output_distribution=Distribution(min=5, max=5, mean=5, std_dev=0.0, total_count=5),
    )
    tokenizer = DummyCustomTokenizer()

    # Simulate what Worker.run() does: reseed the datagen's rng with a worker-specific seed.
    # Worker 0 and Worker 1 use (base_seed + id) % 2**32, so they differ.
    base_seed = 42

    generator_w0 = RandomDataGenerator(api_config, data_config, tokenizer)
    generator_w0.rng = np.random.default_rng((base_seed + 0) % 2**32)

    generator_w1 = RandomDataGenerator(api_config, data_config, tokenizer)
    generator_w1.rng = np.random.default_rng((base_seed + 1) % 2**32)

    lazy = LazyLoadInferenceAPIData(data_index=0)
    result_w0 = generator_w0.load_lazy_data(lazy)
    result_w1 = generator_w1.load_lazy_data(lazy)

    assert isinstance(result_w0, CompletionAPIData)
    assert isinstance(result_w1, CompletionAPIData)
    assert result_w0.prompt != result_w1.prompt, "Workers with different seeds must produce different prompts"


def test_random_datagen_excludes_special_tokens() -> None:
    api_config = APIConfig(type=APIType.Completion, streaming=True)
    data_config = DataConfig(
        type=DataGenType.Random,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )
    tokenizer = DummyCustomTokenizer()

    generator = RandomDataGenerator(api_config, data_config, tokenizer)
    data_gen = generator.get_data()
    lazy_data = next(data_gen)
    assert isinstance(lazy_data, LazyLoadInferenceAPIData)
    real_data = generator.load_lazy_data(lazy_data)

    assert isinstance(real_data, CompletionAPIData)
    # Verify no special tokens in prompt by encoding it back
    encoded_ids = tokenizer.get_tokenizer().encode(real_data.prompt)
    for token in encoded_ids:
        assert token not in [1, 2, 3]


class ChatTemplateDummyCustomTokenizer(DummyCustomTokenizer):
    """Dummy with a 2-word 'chat template' so wrapping math is testable."""

    def has_chat_template(self) -> bool:
        return True

    def apply_chat_template(self, text: str) -> str:
        return f"<user> {text} <assistant>"


def test_random_datagen_use_chat_template_wraps_prompt() -> None:
    api_config = APIConfig(type=APIType.Completion, streaming=True)
    data_config = DataConfig(
        type=DataGenType.Random,
        use_chat_template=True,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )
    tokenizer = ChatTemplateDummyCustomTokenizer()

    generator = RandomDataGenerator(api_config, data_config, tokenizer)
    for i in range(5):
        real_data = generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=i))
        assert isinstance(real_data, CompletionAPIData)
        assert real_data.prompt.startswith("<user> ")
        assert real_data.prompt.endswith(" <assistant>")
        # The configured length targets the fully templated prompt.
        assert tokenizer.count_tokens(real_data.prompt, add_special_tokens=False) == generator.input_lengths[i]
        # Templated prompts must tell the server not to prepend another BOS.
        assert real_data.add_special_tokens is False


def test_random_datagen_without_chat_template_leaves_request_untouched() -> None:
    api_config = APIConfig(type=APIType.Completion, streaming=True)
    data_config = DataConfig(
        type=DataGenType.Random,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )
    generator = RandomDataGenerator(api_config, data_config, DummyCustomTokenizer())
    real_data = generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=0))
    assert isinstance(real_data, CompletionAPIData)
    assert real_data.add_special_tokens is None


def test_random_datagen_use_chat_template_requires_template() -> None:
    api_config = APIConfig(type=APIType.Completion, streaming=True)
    data_config = DataConfig(
        type=DataGenType.Random,
        use_chat_template=True,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )

    class NoTemplateDummy(DummyCustomTokenizer):
        def has_chat_template(self) -> bool:
            return False

    with pytest.raises(ValueError, match="no chat template"):
        RandomDataGenerator(api_config, data_config, NoTemplateDummy())


def test_random_datagen_use_chat_template_min_length_guard() -> None:
    api_config = APIConfig(type=APIType.Completion, streaming=True)
    # Targets of 1-2 tokens cannot exceed the dummy template's 2-token overhead.
    data_config = DataConfig(
        type=DataGenType.Random,
        use_chat_template=True,
        input_distribution=Distribution(min=1, max=2, mean=2, std_dev=1, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )
    with pytest.raises(ValueError, match="chat template overhead"):
        RandomDataGenerator(api_config, data_config, ChatTemplateDummyCustomTokenizer())


def test_random_datagen_distribution_types() -> None:
    api_config = APIConfig(type=APIType.Completion, streaming=True)
    data_config = DataConfig(
        type=DataGenType.Random,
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

    generator = RandomDataGenerator(api_config, data_config, tokenizer)

    # With FIXED type, all generated lengths must be exactly equal to the mean
    assert len(generator.input_lengths) == 5
    for length in generator.input_lengths:
        assert length == 15

    assert len(generator.output_lengths) == 5
    for length in generator.output_lengths:
        assert length == 7


# api.type chat with five random prompts -> get_data() yields lazy requests that
# materialize into /v1/chat/completions payloads with one user message.
async def test_random_datagen_chat_yields_chat_completion_data() -> None:
    api_config = APIConfig(type=APIType.Chat, streaming=True)
    data_config = DataConfig(
        type=DataGenType.Random,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )
    tokenizer = DummyCustomTokenizer()
    generator = RandomDataGenerator(api_config, data_config, tokenizer)

    assert APIType.Chat in generator.get_supported_apis()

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
            streaming=True,
        )
        assert body["messages"] == [{"role": "user", "content": data.messages[0].content}]
        assert body["max_tokens"] == generator.output_lengths[i]


# api.type chat plus data.use_chat_template=true -> construction fails instead
# of applying the tokenizer chat template and server chat template twice.
def test_random_datagen_use_chat_template_rejects_chat_api() -> None:
    api_config = APIConfig(type=APIType.Chat, streaming=True)
    data_config = DataConfig(
        type=DataGenType.Random,
        use_chat_template=True,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )

    with pytest.raises(ValueError, match="cannot be combined with api.type: chat"):
        RandomDataGenerator(api_config, data_config, ChatTemplateDummyCustomTokenizer())


# api.type vllm_generate with five random prompts -> each request carries exactly input_lengths[i] token ids,
# none of them a special id (1, 2, 3) or outside the 1000-id vocabulary, and sends them to
# /inference/v1/generate as drawn, with the request's own output length in sampling_params.
async def test_random_datagen_vllm_generate_yields_token_ids() -> None:
    api_config = APIConfig(type=APIType.VLLMGenerate, streaming=True)
    data_config = DataConfig(
        type=DataGenType.Random,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )
    generator = RandomDataGenerator(api_config, data_config, DummyCustomTokenizer())

    assert APIType.VLLMGenerate in generator.get_supported_apis()

    for i, lazy_data in enumerate(islice(generator.get_data(), 5)):
        assert isinstance(lazy_data, LazyLoadInferenceAPIData)
        data = generator.load_lazy_data(lazy_data)

        assert isinstance(data, VLLMGenerateAPIData)
        assert data.get_route() == "/inference/v1/generate"
        assert len(data.token_ids) == generator.input_lengths[i]
        assert all(isinstance(token_id, int) and 0 <= token_id < 1000 for token_id in data.token_ids)
        assert not {1, 2, 3} & set(data.token_ids)
        assert data.max_tokens == generator.output_lengths[i]

        body = await data.to_request_body(effective_model_name="m", max_tokens=999, ignore_eos=True, streaming=False)
        assert body["token_ids"] == data.token_ids
        assert body["sampling_params"] == {
            "max_tokens": generator.output_lengths[i],
            "ignore_eos": True,
            "detokenize": False,
        }


# api.type vllm_generate with an input length of 0 drawn -> construction fails: the route rejects an empty
# token_ids list, so that request could only fail. A length of 1 is accepted.
def test_random_datagen_vllm_generate_rejects_a_zero_input_length() -> None:
    api_config = APIConfig(type=APIType.VLLMGenerate, streaming=True)
    output_distribution = Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5)
    zero = DataConfig(
        type=DataGenType.Random,
        input_distribution=Distribution(min=0, max=0, mean=0, std_dev=0, total_count=5),
        output_distribution=output_distribution,
    )
    with pytest.raises(ValueError, match=r"Minimum input length \(0\) must be at least 1 with api.type: vllm_generate"):
        RandomDataGenerator(api_config, zero, DummyCustomTokenizer())

    one = DataConfig(
        type=DataGenType.Random,
        input_distribution=Distribution(min=1, max=1, mean=1, std_dev=0, total_count=5),
        output_distribution=output_distribution,
    )
    assert RandomDataGenerator(api_config, one, DummyCustomTokenizer()).input_lengths.tolist() == [1] * 5


# api.type vllm_generate with a normal input distribution whose min is 0 but whose draws for this seed are all
# above it (mean 10, std_dev 1) -> construction fails anyway: the check reads the configured min, so the outcome
# does not depend on the seed.
def test_random_datagen_vllm_generate_rejects_a_configured_min_of_zero_whatever_the_draw() -> None:
    api_config = APIConfig(type=APIType.VLLMGenerate, streaming=True)
    data = DataConfig(
        type=DataGenType.Random,
        input_distribution=Distribution(min=0, max=20, mean=10, std_dev=1, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )
    with pytest.raises(ValueError, match=r"Minimum input length \(0\) must be at least 1 with api.type: vllm_generate"):
        RandomDataGenerator(api_config, data, DummyCustomTokenizer(), seed=0)


# A fixed input distribution sends int(mean) and never clips it to [min, max]: mean 5 with min 0 is accepted with
# api.type vllm_generate, and every length is 5.
def test_random_datagen_vllm_generate_reads_a_fixed_length_from_its_mean() -> None:
    api_config = APIConfig(type=APIType.VLLMGenerate, streaming=True)
    data = DataConfig(
        type=DataGenType.Random,
        input_distribution=Distribution(type=DistributionType.FIXED, min=0, max=10, mean=5, std_dev=0, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )
    assert RandomDataGenerator(api_config, data, DummyCustomTokenizer(), seed=0).input_lengths.tolist() == [5] * 5


# api.type vllm_generate replaying a trace whose second request has 0 context tokens -> construction fails, though the
# input_distribution the trace overrides starts at 16: with a trace, the trace's lengths are the ones checked.
def test_random_datagen_vllm_generate_checks_a_traces_lengths(tmp_path: Path) -> None:
    trace = tmp_path / "trace.csv"
    trace.write_text("TIMESTAMP,ContextTokens,GeneratedTokens\n2023-11-16 18:15:00.00,16,8\n2023-11-16 18:15:01.00,0,8\n")
    data = DataConfig.model_validate(
        {
            "type": "random",
            "trace": {"file": str(trace)},
            "input_distribution": {"min": 16, "max": 16, "mean": 16, "std_dev": 0},
            "output_distribution": {"min": 8, "max": 8, "mean": 8, "std_dev": 0},
        }
    )
    with pytest.raises(ValueError, match=r"Minimum input length \(0\) must be at least 1 with api.type: vllm_generate"):
        RandomDataGenerator(APIConfig(type=APIType.VLLMGenerate, streaming=True), data, DummyCustomTokenizer())


# api.type vllm_generate with input lengths written as an expression -> accepted: DataConfig requires an expression
# to be provably at least 1, so the check keeps reading its draws.
def test_random_datagen_vllm_generate_accepts_an_expression_input_length() -> None:
    api_config = APIConfig(type=APIType.VLLMGenerate, streaming=True)
    data = DataConfig(type=DataGenType.Random, input_distribution="floor(Uniform(1, 4))", output_distribution="8")

    generator = RandomDataGenerator(api_config, data, DummyCustomTokenizer(), total_count=5)

    assert all(1 <= length <= 4 for length in generator.input_lengths.tolist())


# An input length of 0 with api.type completion -> accepted: only vllm_generate sends the prompt as a token_ids
# list that the route rejects when it is empty.
def test_random_datagen_completion_accepts_a_zero_input_length() -> None:
    data = DataConfig(
        type=DataGenType.Random,
        input_distribution=Distribution(min=0, max=0, mean=0, std_dev=0, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )
    generator = RandomDataGenerator(APIConfig(type=APIType.Completion), data, DummyCustomTokenizer())
    assert generator.input_lengths.tolist() == [0] * 5


# api.type vllm_generate plus data.use_chat_template=true -> construction fails: the prompt is token ids, and
# the option would otherwise be ignored without a word.
def test_random_datagen_use_chat_template_rejects_vllm_generate_api() -> None:
    api_config = APIConfig(type=APIType.VLLMGenerate, streaming=True)
    data_config = DataConfig(
        type=DataGenType.Random,
        use_chat_template=True,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )

    with pytest.raises(ValueError, match="not supported with api.type: vllm_generate"):
        RandomDataGenerator(api_config, data_config, ChatTemplateDummyCustomTokenizer())


# api.type responses with five random prompts -> get_data() yields lazy requests that
# materialize into /v1/responses payloads with one user message item.
async def test_random_datagen_responses_yields_responses_data() -> None:
    api_config = APIConfig(type=APIType.Responses, streaming=True)
    data_config = DataConfig(
        type=DataGenType.Random,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )
    tokenizer = DummyCustomTokenizer()
    generator = RandomDataGenerator(api_config, data_config, tokenizer)

    assert APIType.Responses in generator.get_supported_apis()

    for i, lazy_data in enumerate(islice(generator.get_data(), 5)):
        assert isinstance(lazy_data, LazyLoadInferenceAPIData)
        data = generator.load_lazy_data(lazy_data)

        assert isinstance(data, ResponsesAPIData)
        assert data.get_route() == "/v1/responses"
        assert isinstance(data.messages[0].content, str)
        assert tokenizer.count_tokens(data.messages[0].content) == generator.input_lengths[i]

        body = await data.to_request_body(
            effective_model_name="m",
            max_tokens=999,
            ignore_eos=False,
            streaming=True,
        )
        assert body["input"] == [{"type": "message", "role": "user", "content": data.messages[0].content}]
        assert body["max_output_tokens"] == generator.output_lengths[i]


# api.type responses plus data.use_chat_template=true -> construction fails, as for chat:
# the server applies its chat template to the input items.
def test_random_datagen_use_chat_template_rejects_responses_api() -> None:
    api_config = APIConfig(type=APIType.Responses, streaming=True)
    data_config = DataConfig(
        type=DataGenType.Random,
        use_chat_template=True,
        input_distribution=Distribution(min=10, max=20, mean=15, std_dev=2, total_count=5),
        output_distribution=Distribution(min=5, max=10, mean=7, std_dev=1, total_count=5),
    )

    with pytest.raises(ValueError, match="cannot be combined with api.type: responses"):
        RandomDataGenerator(api_config, data_config, ChatTemplateDummyCustomTokenizer())
