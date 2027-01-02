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
"""Unit tests for BillsumConversationsDataGenerator loading, cycling, filtering, and emission."""

import itertools
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from inference_perf.apis import ChatCompletionAPIData, ChatMessage, CompletionAPIData
from inference_perf.config import APIConfig, APIType, DataConfig, Distribution, DistributionType
from inference_perf.datagen.dataset import hf_billsum_datagen
from inference_perf.datagen.dataset.hf_billsum_datagen import BillsumConversationsDataGenerator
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


# Builds a BillsumConversationsDataGenerator backed by an in-memory row list via a monkeypatched loader.
def _make_generator(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    rows: list[object],
    *,
    api_type: APIType = APIType.Completion,
    input_distribution: Distribution | None = None,
    output_distribution: Distribution | None = None,
) -> BillsumConversationsDataGenerator:
    data_file = tmp_path / "billsum.json"
    data_file.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(hf_billsum_datagen, "load_dataset", lambda *a, **k: list(rows))
    data_config = DataConfig(
        path=str(data_file),
        input_distribution=input_distribution,
        output_distribution=output_distribution,
    )
    return BillsumConversationsDataGenerator(APIConfig(type=api_type), data_config, _WhitespaceTokenizer())


# Constructing with path=None raises ValueError noting no dataset path was provided.
def test_init_requires_path() -> None:
    with pytest.raises(ValueError, match="No dataset path provided"):
        BillsumConversationsDataGenerator(APIConfig(type=APIType.Completion), DataConfig(path=None), _WhitespaceTokenizer())


# Constructing with a nonexistent path raises ValueError noting the path does not exist.
def test_init_rejects_missing_path(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(ValueError, match="Path does not exist"):
        BillsumConversationsDataGenerator(
            APIConfig(type=APIType.Completion), DataConfig(path=str(missing)), _WhitespaceTokenizer()
        )


# Constructing with a non-JSON file raises ValueError for invalid dataset path.
def test_init_rejects_non_json_file(tmp_path: Path) -> None:
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid dataset path"):
        BillsumConversationsDataGenerator(
            APIConfig(type=APIType.Completion), DataConfig(path=str(bad_file)), _WhitespaceTokenizer()
        )


# Passing a directory collects only .json file paths and forwards them to load_dataset.
def test_initialize_dataset_from_directory_filters_json_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text("[]", encoding="utf-8")
    (tmp_path / "b.json").write_text("[]", encoding="utf-8")
    (tmp_path / "ignore.csv").write_text("x", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_load(kind: str, *, data_files: list[str], streaming: bool, split: str) -> list[dict[str, object]]:
        captured["kind"] = kind
        captured["data_files"] = sorted(data_files)
        captured["streaming"] = streaming
        captured["split"] = split
        return [{"conversations": [{"from": "human", "value": "prime"}, {"from": "gpt", "value": "ok"}]}]

    monkeypatch.setattr(hf_billsum_datagen, "load_dataset", fake_load)
    gen = BillsumConversationsDataGenerator(
        APIConfig(type=APIType.Completion), DataConfig(path=str(tmp_path)), _WhitespaceTokenizer()
    )

    assert captured == {
        "kind": "json",
        "data_files": [str(tmp_path / "a.json"), str(tmp_path / "b.json")],
        "streaming": True,
        "split": "train",
    }
    assert gen.is_io_distribution_supported() is True
    assert gen.is_shared_prefix_supported() is False


# A directory outside the working directory, holding one two-row rows.json, is read with the real load_dataset:
# the first row primes the iterator, so the first request carries "second prompt".
def test_initialize_dataset_reads_directory_outside_cwd(tmp_path: Path) -> None:
    rows = [
        {"conversations": [{"from": "human", "value": "first prompt"}, {"from": "gpt", "value": "one"}]},
        {"conversations": [{"from": "human", "value": "second prompt"}, {"from": "gpt", "value": "two"}]},
    ]
    (tmp_path / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    gen = BillsumConversationsDataGenerator(
        APIConfig(type=APIType.Completion), DataConfig(path=str(tmp_path)), _WhitespaceTokenizer()
    )

    item = next(gen.get_data())

    assert isinstance(item, CompletionAPIData)
    assert item.prompt == "second prompt"


# Completion mode skips invalid/short/empty/malformed rows, emits valid requests, and wraps around on StopIteration.
def test_get_data_completion_emits_skips_invalid_and_cycles(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # A turn whose .get() raises KeyError exercises the invalid-completion warning path.
    class _ExplodingTurn:
        # Raises KeyError when read as a conversation turn.
        def get(self, key: str) -> object:
            raise KeyError(key)

    rows: list[object] = [
        {"conversations": [{"from": "human", "value": "row zero"}, {"from": "gpt", "value": "summary zero"}]},
        None,
        {"conversations": None},
        {"conversations": [{"from": "human", "value": "only one turn"}]},
        {"conversations": [{"from": "human", "value": ""}, {"from": "gpt", "value": "empty prompt"}]},
        {"conversations": [_ExplodingTurn(), {"from": "gpt", "value": "bad"}]},
        {"conversations": [{"from": "human", "value": "bill text one"}, {"from": "gpt", "value": "short summary"}]},
    ]
    gen = _make_generator(monkeypatch, tmp_path, rows, api_type=APIType.Completion)
    stream = gen.get_data()

    with caplog.at_level("WARNING"):
        first = next(stream)
        # Next call exhausts the iterator, reinitializes it, and yields row zero.
        second = next(stream)

    assert isinstance(first, CompletionAPIData)
    assert first.prompt == "bill text one"
    assert first.max_tokens == 2
    assert isinstance(second, CompletionAPIData)
    assert second.prompt == "row zero"
    assert second.max_tokens == 2
    assert "Skipping invalid completion data" in caplog.text


# Completion mode enforces both input_distribution and output_distribution min/max bounds.
def test_get_data_completion_filters_by_io_distributions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows: list[object] = [
        {"conversations": [{"from": "human", "value": "prime"}, {"from": "gpt", "value": "prime"}]},
        {"conversations": [{"from": "human", "value": "one"}, {"from": "gpt", "value": "two words"}]},
        {"conversations": [{"from": "human", "value": "a b c d"}, {"from": "gpt", "value": "two words"}]},
        {"conversations": [{"from": "human", "value": "two words"}, {"from": "gpt", "value": "one"}]},
        {"conversations": [{"from": "human", "value": "two words"}, {"from": "gpt", "value": "a b c d"}]},
        {"conversations": [{"from": "human", "value": "two words"}, {"from": "gpt", "value": "three fine words"}]},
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


# Chat mode yields each turn in order, with the dataset's "human" and "gpt" sent as "user" and "assistant".
def test_get_data_chat_emits_chat_messages(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows: list[object] = [
        {"conversations": [{"from": "human", "value": "prime"}, {"from": "gpt", "value": "ok"}]},
        {
            "conversations": [
                {"from": "human", "value": "summarize bill"},
                {"from": "gpt", "value": "bill summary"},
            ]
        },
    ]
    gen = _make_generator(monkeypatch, tmp_path, rows, api_type=APIType.Chat)

    item = next(gen.get_data())
    assert isinstance(item, ChatCompletionAPIData)
    assert item.messages == [
        ChatMessage(role="user", content="summarize bill"),
        ChatMessage(role="assistant", content="bill summary"),
    ]


# Turns whose "from" is already a chat API role ("system", "user", "assistant") keep it.
def test_get_data_chat_keeps_api_roles(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    roles = ["system", "user", "assistant"]
    row: dict[str, object] = {"conversations": [{"from": role, "value": f"{role} text"} for role in roles]}
    gen = _make_generator(monkeypatch, tmp_path, [row, row], api_type=APIType.Chat)

    item = next(gen.get_data())
    assert isinstance(item, ChatCompletionAPIData)
    assert [message.role for message in item.messages] == roles


# get_data raises an Exception if api_config.type is changed to an unsupported APIType after initialization.
def test_get_data_rejects_unsupported_api_type(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows: list[object] = [
        {"conversations": [{"from": "human", "value": "prime"}, {"from": "gpt", "value": "ok"}]},
        {"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "yo"}]},
    ]
    gen = _make_generator(monkeypatch, tmp_path, rows, api_type=APIType.Completion)
    gen.api_config = APIConfig(type=APIType.Embeddings)

    with pytest.raises(Exception, match="Unsupported API type"):
        next(gen.get_data())


# Serves `rows` for the first `passes` loads of the file, then fails the load with RuntimeError, so a get_data that
# never gives up fails the test instead of hanging it.
def _limit_passes(monkeypatch: pytest.MonkeyPatch, rows: list[object], passes: int) -> None:
    loads = itertools.count(1)

    def fake_load(*args: object, **kwargs: object) -> list[object]:
        if next(loads) > passes:
            raise RuntimeError(f"still reading after {passes} passes")
        return list(rows)

    monkeypatch.setattr(hf_billsum_datagen, "load_dataset", fake_load)


# Three rows of a 2-word bill and a 1-word summary. An input range of 10-20 words, or an output range of 10-20 words,
# matches none of them: the first request raises ValueError after a full pass over the file.
@pytest.mark.parametrize("filtered", ["input", "output"])
def test_get_data_raises_when_no_row_passes_the_filters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, filtered: str
) -> None:
    limit = Distribution(type=DistributionType.FIXED, min=10, max=20, mean=10, std_dev=0)
    rows: list[object] = [
        {"conversations": [{"from": "human", "value": f"bill {i}"}, {"from": "gpt", "value": "summary"}]} for i in range(3)
    ]
    gen = _make_generator(
        monkeypatch,
        tmp_path,
        rows,
        input_distribution=limit if filtered == "input" else None,
        output_distribution=limit if filtered == "output" else None,
    )
    _limit_passes(monkeypatch, rows, 5)

    with pytest.raises(ValueError, match="No billsum_conversations row can be sent"):
        next(gen.get_data())


# Chat has no length filter, but it skips a conversation of one turn. A file with no other kind raises ValueError.
def test_get_data_chat_raises_when_every_conversation_is_too_short(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows: list[object] = [{"conversations": [{"from": "human", "value": "a bill"}]}] * 2
    gen = _make_generator(monkeypatch, tmp_path, rows, api_type=APIType.Chat)
    _limit_passes(monkeypatch, rows, 5)

    with pytest.raises(ValueError, match="No billsum_conversations row can be sent"):
        next(gen.get_data())


# Only row 0 of two can be sent, and startup already read it. Every later pass reaches it, so four requests all carry
# it, for completion (row 1 is under the 3-word input minimum) and chat (row 1 has one turn).
@pytest.mark.parametrize("api_type", [APIType.Completion, APIType.Chat])
def test_get_data_repeats_the_only_usable_row(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, api_type: APIType) -> None:
    reply = {"from": "gpt", "value": "summary"}
    short: list[object] = [{"from": "human", "value": "short"}]
    rows: list[object] = [
        {"conversations": [{"from": "human", "value": "a long bill"}, reply]},
        {"conversations": short if api_type == APIType.Chat else [*short, reply]},
    ]
    gen = _make_generator(
        monkeypatch,
        tmp_path,
        rows,
        api_type=api_type,
        input_distribution=Distribution(type=DistributionType.FIXED, min=3, max=5, mean=3, std_dev=0),
    )

    sent: list[object] = []
    for item in itertools.islice(gen.get_data(), 4):
        if isinstance(item, CompletionAPIData):
            sent.append(item.prompt)
        elif isinstance(item, ChatCompletionAPIData):
            sent.append(item.messages[0].content)

    assert sent == ["a long bill"] * 4
