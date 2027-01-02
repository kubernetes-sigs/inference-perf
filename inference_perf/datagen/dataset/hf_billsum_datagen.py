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
import os
from typing import Any, Dict, Generator, List, Optional

from datasets import load_dataset
from inference_perf.apis import ChatCompletionAPIData, ChatMessage, CompletionAPIData, InferenceAPIData
from inference_perf.config import APIConfig, APIType, DataConfig
from inference_perf.utils.custom_tokenizer import CustomTokenizer

from ..base import DataGenerator

logger = logging.getLogger(__name__)

# The dataset's speaker names and the chat API roles they stand for. Any other name is sent as it is.
BILLSUM_CHAT_ROLE_MAP = {"human": "user", "gpt": "assistant"}


class BillsumConversationsDataGenerator(DataGenerator):
    def __init__(
        self,
        api_config: APIConfig,
        config: DataConfig,
        tokenizer: Optional[CustomTokenizer],
    ) -> None:
        super().__init__(api_config, config, tokenizer)
        self.config = config
        self._initialize_dataset()

        self.min_num_turns = 2
        self.data_key = "conversations"
        self.role_key = "from"
        self.content_key = "value"

        # Advance the iterator to the first data point
        next(self.billsum_dataset)
        self._dataset_ready = True

    def _initialize_dataset(self) -> None:
        if self.config.path is None:
            raise ValueError("Invalid dataset path: No dataset path provided")
        # check if the path is valid
        if not os.path.exists(self.config.path):
            raise ValueError(f"Invalid dataset path: {self.config.path}. Path does not exist.")
        # depending on whether the dataset is a single file or a directory, we need to load it differently
        if os.path.isfile(self.config.path) and self.config.path.endswith(".json"):
            self.billsum_dataset = iter(load_dataset("json", data_files=self.config.path, streaming=True, split="train"))
        elif os.path.isdir(self.config.path):
            json_files = [os.path.join(self.config.path, f) for f in os.listdir(self.config.path) if f.endswith(".json")]
            self.billsum_dataset = iter(load_dataset("json", data_files=json_files, streaming=True, split="train"))
        else:
            raise ValueError(f"Invalid dataset path: {self.config.path}")

    def __getstate__(self) -> Dict[str, Any]:
        # The streaming dataset's iterator holds an unpicklable generator
        # internally, so a spawn/forkserver worker fails to unpickle the whole
        # generator (#589). Drop it here; __setstate__ leaves it unloaded, and
        # _ensure_dataset_loaded() rebuilds it lazily the first time get_data()
        # actually needs it in this process.
        state = self.__dict__.copy()
        del state["billsum_dataset"]
        state["_dataset_ready"] = False
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)

    def _ensure_dataset_loaded(self) -> None:
        # A Worker process only reaches its own copy of this generator through
        # LazyLoadDataMixin.get_request(), which is a no-op for a generator
        # (like this one) that doesn't implement that mixin: the parent process
        # is the one that calls get_data() and puts the materialized requests on
        # the queue. So a worker's copy never needs the dataset at all, and
        # rebuilding it eagerly on every worker spawn (as __setstate__ used to)
        # cost every worker a redundant dataset open for nothing.
        if not self._dataset_ready:
            self._initialize_dataset()
            next(self.billsum_dataset)
            self._dataset_ready = True

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Chat, APIType.Completion]

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        self._ensure_dataset_loaded()
        if self.billsum_dataset is not None:
            # True while a pass that began at the first row has given no request.
            pass_without_request = False
            while True:
                try:
                    data = next(self.billsum_dataset)
                except StopIteration:
                    if pass_without_request:
                        raise ValueError(
                            "No billsum_conversations row can be sent: each one has fewer than two turns or an empty prompt, "
                            "or has a length outside data.input_distribution or data.output_distribution."
                        ) from None
                    pass_without_request = True
                    self._initialize_dataset()
                    data = next(self.billsum_dataset)

                if (
                    data is None
                    or data[self.data_key] is None
                    or len(data[self.data_key]) < self.min_num_turns
                    or len(data[self.data_key]) == 0
                ):
                    continue

                if self.api_config.type == APIType.Completion:
                    try:
                        prompt = data[self.data_key][0].get(self.content_key)
                        completion = data[self.data_key][1].get(self.content_key)
                        if not prompt:
                            continue
                        assert self.tokenizer is not None
                        prompt_ids = self.tokenizer.get_tokenizer().encode(prompt)
                        prompt_tokens = len(prompt_ids)
                        completion_tokens = self.tokenizer.count_tokens(completion)

                        if self.input_distribution:
                            if prompt_tokens < self.input_distribution.min or prompt_tokens > self.input_distribution.max:
                                continue
                        if self.output_distribution:
                            if (
                                completion_tokens < self.output_distribution.min
                                or completion_tokens > self.output_distribution.max
                            ):
                                continue

                        pass_without_request = False
                        yield CompletionAPIData(prompt=prompt, max_tokens=completion_tokens)
                    except (KeyError, TypeError) as e:
                        logger.warning(f"Skipping invalid completion data: {e}")
                        continue
                elif self.api_config.type == APIType.Chat:
                    assert self.tokenizer is not None
                    messages = []
                    for conversation in data[self.data_key]:
                        speaker = conversation[self.role_key]
                        role = BILLSUM_CHAT_ROLE_MAP.get(speaker, speaker)
                        content = conversation[self.content_key]
                        messages.append(ChatMessage(role=role, content=content))
                    pass_without_request = False
                    yield ChatCompletionAPIData(messages=messages)
                else:
                    raise Exception("Unsupported API type")

    def is_io_distribution_supported(self) -> bool:
        return True

    def is_shared_prefix_supported(self) -> bool:
        return False
