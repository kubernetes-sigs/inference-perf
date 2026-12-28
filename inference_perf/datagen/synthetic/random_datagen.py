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
from pathlib import Path
from typing import Callable, Generator, List, Optional

import numpy as np

from inference_perf.apis import (
    ChatCompletionAPIData,
    ChatMessage,
    CompletionAPIData,
    InferenceAPIData,
    LazyLoadInferenceAPIData,
    ResponsesAPIData,
    VLLMGenerateAPIData,
)
from inference_perf.config import APIConfig, APIType, DataConfig, Distribution, DistributionType, TraceFormat
from inference_perf.utils.custom_tokenizer import CustomTokenizer
from inference_perf.utils.trace_reader import AzurePublicDatasetReader
from ..base import DataGenerator, LazyLoadDataMixin
from ..datagen_utils import (
    generate_random_exact_length_text,
    init_vocab_sampling,
    pregenerate_lengths,
    random_token_ids,
)

logger = logging.getLogger(__name__)


# Random data generator generates random tokens from the model's
# vocabulary for the desired input and output distribution.
class RandomDataGenerator(DataGenerator, LazyLoadDataMixin):
    def __init__(
        self,
        api_config: APIConfig,
        config: DataConfig,
        tokenizer: Optional[CustomTokenizer],
        seed: Optional[int] = None,
        total_count: Optional[int] = None,
    ) -> None:
        super().__init__(api_config, config, tokenizer)

        self.rng: np.random.Generator = np.random.default_rng(seed)

        if self.trace is None:
            # Read the raw config values, not the base-class attributes: those
            # only carry the structured Distribution view, and these fields
            # may hold expression strings.
            input_spec = config.input_distribution
            output_spec = config.output_distribution
            if input_spec is None or output_spec is None:
                raise ValueError("Input and Output Distribution are required for RandomDataGenerator")

            self.input_lengths = pregenerate_lengths(input_spec, total_count, self.rng)
            self.output_lengths = pregenerate_lengths(output_spec, total_count, self.rng)
        else:
            # let's read the trace file and get the input and output lengths
            # Local, not stored on the generator: the reader caches the parsed trace, and keeping it
            # here would pickle the whole trace into every worker that copies this generator.
            if self.trace.format == TraceFormat.AZURE_PUBLIC_DATASET:
                trace_reader = AzurePublicDatasetReader()
            else:
                raise ValueError(f"Unsupported trace format: {self.trace.format}")

            input_lengths_list: List[int] = []
            output_lengths_list: List[int] = []
            for _, input_tokens, output_tokens in trace_reader.load_traces(Path(self.trace.file)):
                input_lengths_list.append(input_tokens)
                output_lengths_list.append(output_tokens)

            self.input_lengths = np.array(input_lengths_list, dtype=np.int64)
            self.output_lengths = np.array(output_lengths_list, dtype=np.int64)

            logger.info(f"Ignoring input and output distributions configurations as trace file {self.trace.file} is provided")

        if self.tokenizer is None:
            raise ValueError("Tokenizer is required for RandomDataGenerator")

        self.vocab_size, self.special_token_ids, self.valid_token_ids = init_vocab_sampling(self.tokenizer)

        if api_config.type == APIType.VLLMGenerate and (min_input := self._smallest_input_length(config)) < 1:
            raise ValueError(
                f"Minimum input length ({min_input}) must be at least 1 with api.type: vllm_generate: "
                "the route rejects an empty token_ids list."
            )

        self.wrap_fn: Optional[Callable[[str], str]] = None
        if config.use_chat_template:
            if api_config.type in (APIType.Chat, APIType.Responses):
                raise ValueError(
                    f"data.use_chat_template cannot be combined with api.type: {api_config.type.value}. "
                    f"The {api_config.type.value} endpoint applies its chat template to the messages it receives; "
                    "using both would apply chat templating twice."
                )
            if api_config.type == APIType.VLLMGenerate:
                raise ValueError(
                    "data.use_chat_template is not supported with api.type: vllm_generate. "
                    "The prompt is sent as the token ids drawn, with no text to apply a chat template to."
                )
            if not self.tokenizer.has_chat_template():
                raise ValueError(
                    "data.use_chat_template is set but the tokenizer has no chat template. "
                    "Point tokenizer.pretrained_model_name_or_path at a chat/instruct model "
                    "or disable use_chat_template."
                )
            # The configured input lengths apply to the fully templated prompt, so a
            # target at or below the template's fixed overhead is unsatisfiable.
            template_overhead = self.tokenizer.count_tokens(self.tokenizer.apply_chat_template(""), add_special_tokens=False)
            min_input = int(self.input_lengths.min())
            if min_input <= template_overhead:
                raise ValueError(
                    f"Minimum input length ({min_input}) must exceed the chat template overhead "
                    f"({template_overhead} tokens) when use_chat_template is set: input lengths "
                    "target the fully templated prompt."
                )
            self.wrap_fn = self.tokenizer.apply_chat_template

    def _generate_random_token_ids(self, length: int) -> List[int]:
        """Generates a list of random token IDs of a specified length."""
        return random_token_ids(self.rng, self.valid_token_ids, length)

    def _generate_exact_length_text(self, target_len: int) -> str:
        """Generates a string that tokenizes to exactly target_len."""
        if self.tokenizer is None:
            raise ValueError("Tokenizer is required for generating exact length prompts.")
        text, _ = generate_random_exact_length_text(
            self.rng, self.valid_token_ids, self.tokenizer, target_len, wrap_fn=self.wrap_fn
        )
        return text

    def get_request_count(self) -> int:
        return min(len(self.input_lengths), len(self.output_lengths))

    def _smallest_input_length(self, config: DataConfig) -> int:
        """The smallest input length the config allows, not the smallest one this seed drew.

        A Distribution's draws are clipped into [min, max], so a min below 1 allows an empty prompt on some seed;
        fixed sends int(mean) and ignores the bounds. Expression strings and traces keep the smallest length drawn.
        """
        spec = config.input_distribution
        if self.trace is None and isinstance(spec, Distribution):
            return int(spec.mean) if spec.type == DistributionType.FIXED else spec.min
        return int(self.input_lengths.min())

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Completion, APIType.Chat, APIType.VLLMGenerate, APIType.Responses]

    def is_io_distribution_supported(self) -> bool:
        return True

    def is_shared_prefix_supported(self) -> bool:
        return False

    def load_lazy_data(self, data: LazyLoadInferenceAPIData) -> InferenceAPIData:
        n = data.data_index

        if self.tokenizer is None:
            raise ValueError("Tokenizer is required for RandomDataGenerator")

        if self.api_config.type == APIType.Completion:
            length = self.input_lengths[n % len(self.input_lengths)]
            text = self._generate_exact_length_text(length)
            # Templated prompts already embed their special tokens; ask the server
            # not to prepend another BOS so its prefill count matches the target.
            add_special_tokens = False if self.wrap_fn is not None else None
            return CompletionAPIData(
                prompt=text,
                max_tokens=self.output_lengths[n % len(self.output_lengths)],
                add_special_tokens=add_special_tokens,
            )
        elif self.api_config.type == APIType.Chat:
            length = self.input_lengths[n % len(self.input_lengths)]
            text = self._generate_exact_length_text(length)
            return ChatCompletionAPIData(
                messages=[ChatMessage(role="user", content=text)],
                max_tokens=self.output_lengths[n % len(self.output_lengths)],
            )
        elif self.api_config.type == APIType.VLLMGenerate:
            # The drawn ids are the prompt: no decode and re-encode, so the length is exact by construction.
            length = self.input_lengths[n % len(self.input_lengths)]
            return VLLMGenerateAPIData(
                token_ids=self._generate_random_token_ids(length),
                max_tokens=self.output_lengths[n % len(self.output_lengths)],
            )
        elif self.api_config.type == APIType.Responses:
            length = self.input_lengths[n % len(self.input_lengths)]
            text = self._generate_exact_length_text(length)
            return ResponsesAPIData(
                messages=[ChatMessage(role="user", content=text)],
                max_tokens=self.output_lengths[n % len(self.output_lengths)],
            )
        else:
            raise Exception("Unsupported API type")

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        if self.api_config.type not in self.get_supported_apis():
            raise Exception(
                f"Unsupported API type: {self.api_config}. RandomDataGenerator only supports Completion, Chat, VLLMGenerate and Responses."
            )

        i = 0
        while True:
            yield LazyLoadInferenceAPIData(data_index=i)
            i += 1
