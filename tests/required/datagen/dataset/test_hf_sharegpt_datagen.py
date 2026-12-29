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

import json
from pathlib import Path
from typing import Optional
from unittest.mock import Mock

import pytest
from inference_perf.apis import CompletionAPIData, InferenceAPIData
from inference_perf.config import APIConfig, APIType, DataConfig, Distribution
from inference_perf.datagen.dataset.hf_sharegpt_datagen import HFShareGPTDataGenerator


def test_get_conversation_turn_content_dict() -> None:
    # We bypass __init__ to avoid actually loading the dataset
    generator = HFShareGPTDataGenerator.__new__(HFShareGPTDataGenerator)
    generator.data_key = "conversations"
    generator.content_key = "value"

    data = {"conversations": [{"from": "human", "value": "madoka"}, {"from": "gpt", "value": "magika"}]}

    assert generator.get_conversation_turn_content(data, 0) == "madoka"
    assert generator.get_conversation_turn_content(data, 1) == "magika"


def test_get_conversation_turn_content_json_string() -> None:
    generator = HFShareGPTDataGenerator.__new__(HFShareGPTDataGenerator)
    generator.data_key = "conversations"
    generator.content_key = "value"

    # https://github.com/kubernetes-sigs/inference-perf/issues/429:
    # The dataset sometimes contains a string containing a JSON
    # object rather than the object itself for some reason.
    data = {
        "conversations": [
            json.dumps({"from": "human", "value": "madoka"}),
            json.dumps({"from": "gpt", "value": "magika"}),
        ]
    }

    assert generator.get_conversation_turn_content(data, 0) == "madoka"
    assert generator.get_conversation_turn_content(data, 1) == "magika"


def test_get_conversation_turn_content_unsupported_type() -> None:
    generator = HFShareGPTDataGenerator.__new__(HFShareGPTDataGenerator)
    generator.data_key = "conversations"
    generator.content_key = "value"

    data = {
        "conversations": [
            123,  # Invalid type
            ["madoka"],  # Invalid type
        ]
    }

    with pytest.raises(Exception, match="Conversation from upstream gave unsupported type: int"):
        generator.get_conversation_turn_content(data, 0)

    with pytest.raises(Exception, match="Conversation from upstream gave unsupported type: list"):
        generator.get_conversation_turn_content(data, 1)


def test_get_anthropic_messages_data_rejects_unexpected_chat_data() -> None:
    generator = HFShareGPTDataGenerator.__new__(HFShareGPTDataGenerator)
    # Deliberately stub the instance past its real types: the test only needs
    # get_anthropic_messages_data to reject a non-chat payload, so the tokenizer is never used
    # and get_chat_data is replaced with a generator of the wrong element type on purpose.
    generator.tokenizer = object()  # type: ignore[assignment]
    generator.get_chat_data = lambda: iter([CompletionAPIData(prompt="hello")])  # type: ignore[method-assign,assignment,return-value]

    with pytest.raises(Exception, match="Expected ChatCompletionAPIData, got CompletionAPIData"):
        next(generator.get_anthropic_messages_data())


def test_completion_encodes_the_prompt_only_when_filtering_by_input_length(tmp_path: Path) -> None:
    # The prompt count is only used by the input_distribution filter, so without that filter
    # encoding the prompt is wasted work on every request (#940).
    path = tmp_path / "rows.json"
    path.write_text(
        json.dumps([{"conversations": [{"from": "human", "value": "question"}, {"from": "gpt", "value": "answer"}]}])
    )

    def first_request(input_distribution: Optional[Distribution]) -> tuple[InferenceAPIData, Mock]:
        tokenizer = Mock()
        tokenizer.get_tokenizer.return_value.encode.return_value = [1, 2]
        tokenizer.count_tokens.return_value = 7
        config = DataConfig(path=str(path), input_distribution=input_distribution)
        generator = HFShareGPTDataGenerator(APIConfig(type=APIType.Completion), config, tokenizer)
        return next(generator.get_data()), tokenizer

    unfiltered, tokenizer = first_request(None)
    tokenizer.get_tokenizer.return_value.encode.assert_not_called()
    tokenizer.count_tokens.assert_called_once_with("answer")

    filtered, tokenizer = first_request(Distribution(min=1, max=10))
    tokenizer.get_tokenizer.return_value.encode.assert_called_once_with("question")

    assert unfiltered == filtered == CompletionAPIData(prompt="question", max_tokens=7)
