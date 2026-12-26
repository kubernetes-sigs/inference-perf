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
"""Unit tests for InfinityInstructDataGenerator loading, filtering, and emission."""

import itertools
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from inference_perf.apis import ChatCompletionAPIData, ChatMessage, CompletionAPIData
from inference_perf.config import APIConfig, APIType, DataConfig, Distribution, DistributionType
from inference_perf.datagen.dataset import infinity_instruct_datagen
from inference_perf.datagen.dataset.infinity_instruct_datagen import InfinityInstructDataGenerator
from inference_perf.utils.custom_tokenizer import CustomTokenizer


class _WhitespaceTokenizer(CustomTokenizer):
    # Creates an offline tokenizer stub that counts tokens by whitespace splitting.
    def __init__(self) -> None:
        inner = MagicMock()
        inner.encode.side_effect = lambda text: text.split()
        self.tokenizer = inner

    # Counts whitespace-delimited words in text.
    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())


# Builds an InfinityInstructDataGenerator backed by an in-memory row list via a monkeypatched loader.
def _make_generator(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    rows: list[object],
    *,
    api_type: APIType = APIType.Completion,
    input_distribution: Distribution | None = None,
    output_distribution: Distribution | None = None,
) -> InfinityInstructDataGenerator:
    data_file = tmp_path / "infinity.json"
    data_file.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(infinity_instruct_datagen, "load_dataset", lambda *a, **k: list(rows))
    data_config = DataConfig(
        path=str(data_file),
        input_distribution=input_distribution,
        output_distribution=output_distribution,
    )
    return InfinityInstructDataGenerator(APIConfig(type=api_type), data_config, _WhitespaceTokenizer())


# Constructing with path=None raises ValueError before attempting to load any dataset.
def test_init_requires_path() -> None:
    with pytest.raises(ValueError, match="path is not provided"):
        InfinityInstructDataGenerator(APIConfig(type=APIType.Completion), DataConfig(path=None), _WhitespaceTokenizer())


# Constructing with a missing path raises ValueError noting the path does not exist.
def test_init_rejects_missing_path(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(ValueError, match="Path does not exist"):
        InfinityInstructDataGenerator(
            APIConfig(type=APIType.Completion), DataConfig(path=str(missing)), _WhitespaceTokenizer()
        )


# Constructing with a non-JSON file raises ValueError for invalid dataset path.
def test_init_rejects_non_json_file(tmp_path: Path) -> None:
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid dataset path"):
        InfinityInstructDataGenerator(
            APIConfig(type=APIType.Completion), DataConfig(path=str(bad_file)), _WhitespaceTokenizer()
        )


# Passing a directory collects only its .json file paths and forwards them to load_dataset.
def test_load_dataset_from_directory_filters_json_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "part1.json").write_text("[]", encoding="utf-8")
    (tmp_path / "part2.json").write_text("[]", encoding="utf-8")
    (tmp_path / "readme.txt").write_text("ignore", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_load(kind: str, *, data_files: list[str], streaming: bool, split: str) -> list[dict[str, object]]:
        captured["kind"] = kind
        captured["data_files"] = sorted(data_files)
        captured["streaming"] = streaming
        captured["split"] = split
        return [{"conversations": [{"from": "human", "value": "prime"}]}]

    monkeypatch.setattr(infinity_instruct_datagen, "load_dataset", fake_load)
    gen = InfinityInstructDataGenerator(
        APIConfig(type=APIType.Completion), DataConfig(path=str(tmp_path)), _WhitespaceTokenizer()
    )

    assert captured == {
        "kind": "json",
        "data_files": [str(tmp_path / "part1.json"), str(tmp_path / "part2.json")],
        "streaming": True,
        "split": "train",
    }
    assert gen.is_io_distribution_supported() is True
    assert gen.is_shared_prefix_supported() is False


# A directory outside the working directory, holding one two-row rows.json, is read with the real load_dataset:
# the first row primes the iterator, so the first request carries "second prompt".
def test_load_dataset_reads_directory_outside_cwd(tmp_path: Path) -> None:
    rows = [
        {"conversations": [{"from": "human", "value": "first prompt"}, {"from": "gpt", "value": "one"}]},
        {"conversations": [{"from": "human", "value": "second prompt"}, {"from": "gpt", "value": "two"}]},
    ]
    (tmp_path / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    gen = InfinityInstructDataGenerator(
        APIConfig(type=APIType.Completion), DataConfig(path=str(tmp_path)), _WhitespaceTokenizer()
    )

    item = next(gen.get_data())

    assert isinstance(item, CompletionAPIData)
    assert item.prompt == "second prompt"


# Completion mode joins all non-final turns into prompt, sets max_tokens from the gpt turn, and skips malformed rows.
def test_get_data_completion_emits_valid_rows_and_skips_invalid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    rows: list[object] = [
        {"conversations": [{"from": "human", "value": "priming row"}]},
        None,
        {"other": []},
        {"conversations": None},
        {"conversations": []},
        {"conversations": [{"from": "human", "value": "no gpt reply"}]},
        {"conversations": [{"from": "human", "value": ""}, {"from": "gpt", "value": "nonempty"}]},
        {"conversations": [{"from": "human", "value": "prompt"}, {"from": "gpt", "value": ""}]},
        {"conversations": [{"from": "human", "value": 123}, {"from": "gpt", "value": "bad prompt type"}]},
        {
            "conversations": [
                {"from": "human", "value": "first turn"},
                {"from": "gpt", "value": "middle reply"},
                {"from": "human", "value": "second turn"},
                {"from": "gpt", "value": "final answer here"},
            ]
        },
    ]
    gen = _make_generator(monkeypatch, tmp_path, rows, api_type=APIType.Completion)

    with caplog.at_level("WARNING"):
        item = next(gen.get_data())

    assert isinstance(item, CompletionAPIData)
    assert item.prompt == "first turn\nmiddle reply\nsecond turn"
    assert item.max_tokens == 3
    assert "Skipping invalid completion data" in caplog.text


# Completion mode enforces both input_distribution and output_distribution min/max token bounds.
def test_get_data_completion_filters_by_io_distributions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows: list[object] = [
        {"conversations": [{"from": "human", "value": "prime"}]},
        # prompt too short (1 < 2)
        {"conversations": [{"from": "human", "value": "one"}, {"from": "gpt", "value": "ok reply"}]},
        # prompt too long (5 > 3)
        {"conversations": [{"from": "human", "value": "a b c d e"}, {"from": "gpt", "value": "ok reply"}]},
        # output too short (1 < 2)
        {"conversations": [{"from": "human", "value": "two words"}, {"from": "gpt", "value": "short"}]},
        # output too long (4 > 3)
        {"conversations": [{"from": "human", "value": "two words"}, {"from": "gpt", "value": "one two three four"}]},
        # within both [2, 3] bounds
        {"conversations": [{"from": "human", "value": "two words"}, {"from": "gpt", "value": "just right now"}]},
    ]
    gen = _make_generator(
        monkeypatch,
        tmp_path,
        rows,
        api_type=APIType.Completion,
        input_distribution=Distribution(type=DistributionType.FIXED, min=2, max=3, mean=2, std_dev=0),
        output_distribution=Distribution(type=DistributionType.FIXED, min=2, max=3, mean=2, std_dev=0),
    )

    item = next(gen.get_data())
    assert isinstance(item, CompletionAPIData)
    assert item.prompt == "two words"
    assert item.max_tokens == 3


# Chat mode maps human/gpt roles, drops empty-value turns, logs malformed records, and yields ChatCompletionAPIData.
def test_get_data_chat_maps_roles_and_skips_empty_or_malformed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class _ExplodingTurn:
        # Raises KeyError when inspected as a conversation turn.
        def get(self, key: str) -> object:
            raise KeyError(key)

    rows: list[object] = [
        {"conversations": [{"from": "human", "value": "prime"}]},
        {"conversations": [{"from": "human", "value": ""}, {"from": "gpt", "value": None}]},
        {"conversations": [_ExplodingTurn()]},
        {
            "conversations": [
                {"from": "human", "value": "hello"},
                {"from": "gpt", "value": ""},
                {"from": "gpt", "value": "world"},
            ]
        },
    ]
    gen = _make_generator(monkeypatch, tmp_path, rows, api_type=APIType.Chat)

    with caplog.at_level("WARNING"):
        item = next(gen.get_data())

    assert isinstance(item, ChatCompletionAPIData)
    assert item.messages == [ChatMessage(role="user", content="hello"), ChatMessage(role="assistant", content="world")]
    assert "Skipping invalid chat data" in caplog.text


# Three rows, five requests: the first pass starts at "b" because "a" primes the iterator, and the
# rows then start over from the first one, so the prompts are b, c, a, b, c.
@pytest.mark.parametrize("api_type", [APIType.Completion, APIType.Chat])
def test_get_data_starts_over_after_the_last_row(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, api_type: APIType) -> None:
    rows: list[object] = [
        {"conversations": [{"from": "human", "value": prompt}, {"from": "gpt", "value": "reply"}]} for prompt in "abc"
    ]
    gen = _make_generator(monkeypatch, tmp_path, rows, api_type=api_type)

    prompts = []
    for item in itertools.islice(gen.get_data(), 5):
        if isinstance(item, ChatCompletionAPIData):
            prompts.append(item.messages[0].content)
        else:
            assert isinstance(item, CompletionAPIData)
            prompts.append(item.prompt)

    assert prompts == ["b", "c", "a", "b", "c"]


# A one-row file: the only row primes the iterator, and is still the first request.
def test_get_data_reads_a_single_row_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows: list[object] = [{"conversations": [{"from": "human", "value": "only"}, {"from": "gpt", "value": "reply"}]}]
    gen = _make_generator(monkeypatch, tmp_path, rows)

    item = next(gen.get_data())

    assert isinstance(item, CompletionAPIData)
    assert item.prompt == "only"


# Two rows with one-word prompts and a minimum input length of 5: no row can become a request, so
# get_data raises a ValueError after one full pass instead of rereading the file forever.
def test_get_data_raises_when_no_row_is_usable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows: list[object] = [
        {"conversations": [{"from": "human", "value": prompt}, {"from": "gpt", "value": "reply"}]} for prompt in "ab"
    ]
    gen = _make_generator(
        monkeypatch,
        tmp_path,
        rows,
        input_distribution=Distribution(type=DistributionType.FIXED, min=5, max=5, mean=5, std_dev=0),
    )

    with pytest.raises(ValueError, match="No usable conversation in .*infinity.json"):
        next(gen.get_data())


# get_data raises an Exception if api_config.type is changed to an unsupported APIType after initialization.
def test_get_data_rejects_unsupported_api_type(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows: list[object] = [
        {"conversations": [{"from": "human", "value": "prime"}]},
        {"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "yo"}]},
    ]
    gen = _make_generator(monkeypatch, tmp_path, rows, api_type=APIType.Completion)
    gen.api_config = APIConfig(type=APIType.Embeddings)

    with pytest.raises(Exception, match="Unsupported API type"):
        next(gen.get_data())
