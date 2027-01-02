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
"""Unit tests for CNNDailyMailDataGenerator loading, filtering, and emission."""

import itertools
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from inference_perf.apis import CompletionAPIData
from inference_perf.config import APIConfig, APIType, DataConfig, Distribution, DistributionType
from inference_perf.datagen.dataset import cnn_dailymail_datagen
from inference_perf.datagen.dataset.cnn_dailymail_datagen import CNNDailyMailDataGenerator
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


# Builds a CNNDailyMailDataGenerator backed by an in-memory row list via a monkeypatched loader.
def _make_generator(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    rows: list[object],
    *,
    input_distribution: Distribution | None = None,
    output_distribution: Distribution | None = None,
) -> CNNDailyMailDataGenerator:
    data_file = tmp_path / "cnn.json"
    data_file.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(cnn_dailymail_datagen, "load_dataset", lambda *a, **k: list(rows))
    data_config = DataConfig(
        path=str(data_file),
        input_distribution=input_distribution,
        output_distribution=output_distribution,
    )
    return CNNDailyMailDataGenerator(APIConfig(type=APIType.Completion), data_config, _WhitespaceTokenizer())


# Passing tokenizer=None raises ValueError because CNNDailyMailDataGenerator requires a tokenizer.
def test_init_requires_tokenizer(tmp_path: Path) -> None:
    data_file = tmp_path / "cnn.json"
    data_file.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="CustomTokenizer instance cannot be None"):
        CNNDailyMailDataGenerator(APIConfig(type=APIType.Completion), DataConfig(path=str(data_file)), None)


# Passing a nonexistent path raises ValueError noting the path does not exist.
def test_init_rejects_missing_path(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(ValueError, match="Path does not exist"):
        CNNDailyMailDataGenerator(APIConfig(type=APIType.Completion), DataConfig(path=str(missing)), _WhitespaceTokenizer())


# Passing a non-JSON file raises ValueError for invalid dataset path.
def test_init_rejects_non_json_file(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid dataset path"):
        CNNDailyMailDataGenerator(APIConfig(type=APIType.Completion), DataConfig(path=str(bad_file)), _WhitespaceTokenizer())


# Passing a directory loads only its .json file paths and exposes IO-distribution capability flags.
def test_open_dataset_from_directory_filters_json_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "shard1.json").write_text("[]", encoding="utf-8")
    (tmp_path / "shard2.json").write_text("[]", encoding="utf-8")
    (tmp_path / "notes.md").write_text("ignore", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_load(kind: str, *, data_files: list[str], streaming: bool, split: str) -> list[dict[str, str]]:
        captured["kind"] = kind
        captured["data_files"] = sorted(data_files)
        captured["streaming"] = streaming
        captured["split"] = split
        return [{"article": "prime article", "highlights": "prime summary"}]

    monkeypatch.setattr(cnn_dailymail_datagen, "load_dataset", fake_load)
    gen = CNNDailyMailDataGenerator(APIConfig(type=APIType.Completion), DataConfig(path=str(tmp_path)), _WhitespaceTokenizer())

    assert captured == {
        "kind": "json",
        "data_files": [str(tmp_path / "shard1.json"), str(tmp_path / "shard2.json")],
        "streaming": True,
        "split": "train",
    }
    assert gen.is_io_distribution_supported() is True
    assert gen.is_shared_prefix_supported() is False


# A directory outside the working directory, holding one two-row rows.json, is read with the real load_dataset:
# the first row primes the iterator, so the first request carries "second article".
def test_open_dataset_reads_directory_outside_cwd(tmp_path: Path) -> None:
    rows = [{"article": "first article", "highlights": "one"}, {"article": "second article", "highlights": "two"}]
    (tmp_path / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    gen = CNNDailyMailDataGenerator(APIConfig(type=APIType.Completion), DataConfig(path=str(tmp_path)), _WhitespaceTokenizer())

    item = next(gen.get_data())

    assert isinstance(item, CompletionAPIData)
    assert item.prompt == "second article"


# Omitting path loads the default abisee/cnn_dailymail 3.0.0 streaming train split through load_dataset_with_deadline.
def test_open_dataset_default_hub_path(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_load(name: str, version: str, *, streaming: bool, split: str) -> list[dict[str, str]]:
        captured["name"] = name
        captured["version"] = version
        captured["streaming"] = streaming
        captured["split"] = split
        return [
            {"article": "first article", "highlights": "first summary"},
            {"article": "second article", "highlights": "second summary text"},
        ]

    monkeypatch.setattr(cnn_dailymail_datagen, "load_dataset", fake_load)
    gen = CNNDailyMailDataGenerator(APIConfig(type=APIType.Completion), DataConfig(path=None), _WhitespaceTokenizer())
    item = next(gen.get_data())

    assert captured == {"name": "abisee/cnn_dailymail", "version": "3.0.0", "streaming": True, "split": "train"}
    assert isinstance(item, CompletionAPIData)
    assert item.prompt == "second article"
    assert item.max_tokens == 3


# get_data skips None/missing/empty/malformed rows, emits valid CompletionAPIData, and cycles back to row 0.
def test_get_data_skips_invalid_rows_and_cycles(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class _ExplodingTokenizer(_WhitespaceTokenizer):
        # Raises TypeError on a sentinel highlights string so the error handler is exercised.
        def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
            if text == "BAD":
                raise TypeError("non-string token input")
            return super().count_tokens(text, add_special_tokens=add_special_tokens)

    rows: list[object] = [
        {"article": "first article", "highlights": "one two"},
        None,
        {"article": None, "highlights": "summary"},
        {"article": "article text", "highlights": None},
        {"article": "", "highlights": "summary"},
        {"article": "trigger error", "highlights": "BAD"},
        {"article": "valid article text", "highlights": "three word summary"},
    ]
    data_file = tmp_path / "cnn.json"
    data_file.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(cnn_dailymail_datagen, "load_dataset", lambda *a, **k: list(rows))
    gen = CNNDailyMailDataGenerator(APIConfig(type=APIType.Completion), DataConfig(path=str(data_file)), _ExplodingTokenizer())

    stream = gen.get_data()
    with caplog.at_level("WARNING"):
        first = next(stream)
        second = next(stream)

    assert isinstance(first, CompletionAPIData)
    assert first.prompt == "valid article text"
    assert first.max_tokens == 3
    assert isinstance(second, CompletionAPIData)
    assert second.prompt == "first article"
    assert second.max_tokens == 2
    assert "Skipping invalid completion data" in caplog.text


# get_data filters out articles and highlights outside input_distribution and output_distribution bounds.
def test_get_data_filters_by_io_distributions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows: list[object] = [
        {"article": "prime", "highlights": "prime"},
        {"article": "one", "highlights": "two words"},
        {"article": "a b c d", "highlights": "two words"},
        {"article": "two words", "highlights": "one"},
        {"article": "two words", "highlights": "a b c d"},
        {"article": "two words", "highlights": "two fine words"},
    ]
    gen = _make_generator(
        monkeypatch,
        tmp_path,
        rows,
        input_distribution=Distribution(type=DistributionType.FIXED, min=2, max=3, mean=2, std_dev=0),
        output_distribution=Distribution(type=DistributionType.FIXED, min=2, max=3, mean=2, std_dev=0),
    )

    item = next(gen.get_data())
    assert isinstance(item, CompletionAPIData)
    assert item.prompt == "two words"
    assert item.max_tokens == 3


# get_data raises an Exception when api_config.type is mutated to a non-Completion type.
def test_get_data_rejects_unsupported_api_type(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows: list[object] = [{"article": "prime", "highlights": "ok"}]
    gen = _make_generator(monkeypatch, tmp_path, rows)
    gen.api_config = APIConfig(type=APIType.Chat)

    with pytest.raises(Exception, match="Unsupported API type"):
        next(gen.get_data())


# Cuts the generator's row stream off after `reads` more rows, so a get_data that never gives up fails the test
# ("generator raised StopIteration") instead of hanging it.
def _limit_reads(gen: CNNDailyMailDataGenerator, reads: int) -> None:
    gen.cnn_dailymail_dataset = itertools.islice(gen.cnn_dailymail_dataset, reads)


# Three rows of 2-word articles and 1-word highlights. An input range of 10-20 words, or an output range of 10-20
# words, matches none of them: the first request raises ValueError after one pass over the file.
@pytest.mark.parametrize("filtered", ["input", "output"])
def test_get_data_raises_when_no_row_passes_the_filters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, filtered: str
) -> None:
    limit = Distribution(type=DistributionType.FIXED, min=10, max=20, mean=10, std_dev=0)
    gen = _make_generator(
        monkeypatch,
        tmp_path,
        [{"article": f"article {i}", "highlights": "summary"} for i in range(3)],
        input_distribution=limit if filtered == "input" else None,
        output_distribution=limit if filtered == "output" else None,
    )
    _limit_reads(gen, 30)

    with pytest.raises(ValueError, match="No cnn_dailymail row can be sent"):
        next(gen.get_data())


# Only row 0 of three passes the 3-word input minimum, and startup already read it. The passes after the first one
# reach it, so four requests all carry it.
def test_get_data_repeats_the_only_row_that_passes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows: list[object] = [{"article": text, "highlights": "summary"} for text in ("a long article", "short", "brief")]
    gen = _make_generator(
        monkeypatch,
        tmp_path,
        rows,
        input_distribution=Distribution(type=DistributionType.FIXED, min=3, max=5, mean=3, std_dev=0),
    )
    _limit_reads(gen, 30)

    items = list(itertools.islice(gen.get_data(), 4))

    assert [item.prompt for item in items if isinstance(item, CompletionAPIData)] == ["a long article"] * 4
