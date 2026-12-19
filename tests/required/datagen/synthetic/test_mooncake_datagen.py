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
"""Unit tests for MooncakeTraceDataGenerator: prompt lengths, the prefix structure hash_ids describe, and determinism."""

import json
import logging
import pickle
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, TypedDict

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from inference_perf.apis import ChatCompletionAPIData, CompletionAPIData, InferenceAPIData, LazyLoadInferenceAPIData
from inference_perf.config import (
    APIConfig,
    APIType,
    CustomTokenizerConfig,
    DataConfig,
    DataGenType,
    Distribution,
    TraceConfig,
    TraceFormat,
)
import inference_perf.datagen.synthetic.mooncake_datagen as mooncake_datagen
from inference_perf.datagen.synthetic.mooncake_datagen import DEFAULT_CORPUS, MooncakeTraceDataGenerator, _Starts
from inference_perf.utils.custom_tokenizer import CustomTokenizer

BLOCK = 16


class Row(TypedDict):
    timestamp: int
    input_length: int
    output_length: int
    hash_ids: List[int]


# Rows 0, 1 and 4 share their first 8 hash_ids, rows 2 and 3 their first 3, rows 5 and 9 have none, and the rest
# share nothing. Row 4's last block is partial (200 = 12.5 blocks), row 7 has a tail past its two named blocks, and
# row 8 is two tokens, a sliver of one block.
TRACE: List[Row] = [
    {"timestamp": 0, "input_length": 160, "output_length": 8, "hash_ids": list(range(8)) + [100, 101]},
    {"timestamp": 200, "input_length": 144, "output_length": 16, "hash_ids": list(range(8)) + [102]},
    {"timestamp": 400, "input_length": 64, "output_length": 12, "hash_ids": [200, 201, 202, 203]},
    {"timestamp": 1500, "input_length": 80, "output_length": 24, "hash_ids": [200, 201, 202, 300, 301]},
    {"timestamp": 1600, "input_length": 200, "output_length": 10, "hash_ids": list(range(8)) + list(range(400, 405))},
    {"timestamp": 1700, "input_length": 40, "output_length": 40, "hash_ids": []},
    {"timestamp": 1800, "input_length": 300, "output_length": 20, "hash_ids": list(range(500, 519))},
    {"timestamp": 3000, "input_length": 96, "output_length": 14, "hash_ids": [600, 601]},
    {"timestamp": 3100, "input_length": 2, "output_length": 32, "hash_ids": [700]},
    {"timestamp": 3200, "input_length": 120, "output_length": 18, "hash_ids": []},
]
SHARED = [(0, 1, 8), (0, 4, 8), (1, 4, 8), (2, 3, 3)]
DISJOINT = [(5, 0), (5, 9), (6, 7), (0, 2), (9, 6)]


# Writes the rows as a Mooncake .jsonl trace.
def _trace(path: Path, rows: Sequence[Row] = TRACE) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


# Saves a tokenizer where CustomTokenizer loads it from, adding a BOS (<s>, id 0) to every prompt when bos is set.
def _save(tokenizer: Tokenizer, directory: Path, bos: bool) -> CustomTokenizerConfig:
    if bos:
        tokenizer.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 0)])
    tokenizer.save(str(directory / "tokenizer.json"))
    config = {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<s>"}
    (directory / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    return CustomTokenizerConfig(pretrained_model_name_or_path=str(directory))


# A byte-level BPE trained on the first 150k characters of the prompt corpus: real merges, no Hub download.
def _bpe_tokenizer(directory: Path, bos: bool) -> CustomTokenizer:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=1000, special_tokens=["<s>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False
    )
    tokenizer.train_from_iterator([DEFAULT_CORPUS.read_text(encoding="utf-8")[:150_000]], trainer=trainer)
    return CustomTokenizer(_save(tokenizer, directory, bos))


# A 300k-character slice of the corpus, so a test tokenizes it in well under a second.
@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("corpus") / "corpus.txt"
    path.write_text(DEFAULT_CORPUS.read_text(encoding="utf-8")[:300_000], encoding="utf-8")
    return path


# The BPE above, with a BOS (bos) and without one (plain).
@pytest.fixture(scope="module", params=["bos", "plain"])
def bpe(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> CustomTokenizer:
    return _bpe_tokenizer(tmp_path_factory.mktemp(request.param), bos=request.param == "bos")


# A generator over TRACE for the given API, block_size 16 and base seed 42.
def _generator(
    trace: Path, tokenizer: CustomTokenizer, corpus: Path, api: APIType = APIType.Completion, seed: int = 42
) -> MooncakeTraceDataGenerator:
    data = DataConfig(
        type=DataGenType.Random, trace=TraceConfig(file=str(trace), format=TraceFormat.MOONCAKE, block_size=BLOCK)
    )
    return MooncakeTraceDataGenerator(APIConfig(type=api), data, tokenizer, seed=seed, corpus_path=corpus)


# Request i as the generator hands it to a worker.
def _request(generator: MooncakeTraceDataGenerator, i: int) -> InferenceAPIData:
    return generator.load_lazy_data(LazyLoadInferenceAPIData(data_index=i))


# The prompt text of request i: the completion prompt or the chat user message.
def _prompt(generator: MooncakeTraceDataGenerator, i: int) -> str:
    request = _request(generator, i)
    if isinstance(request, CompletionAPIData):
        return request.prompt
    assert isinstance(request, ChatCompletionAPIData)
    content = request.messages[0].content
    assert isinstance(content, str)
    return content


# The max_tokens request i asks for.
def _max_tokens(generator: MooncakeTraceDataGenerator, i: int) -> int:
    request = _request(generator, i)
    assert isinstance(request, (CompletionAPIData, ChatCompletionAPIData))
    return request.max_tokens


# Every row of TRACE through the BPE, with and without a BOS. Expects each prompt to tokenize (special tokens
# counted, as data.type random counts them) to the row's input_length and max_tokens to equal output_length.
@pytest.mark.parametrize("api", [APIType.Completion, APIType.Chat])
def test_prompt_and_output_lengths_match_the_trace(tmp_path: Path, bpe: CustomTokenizer, corpus: Path, api: APIType) -> None:
    generator = _generator(_trace(tmp_path / "trace.jsonl"), bpe, corpus, api)
    for i, row in enumerate(TRACE):
        assert bpe.count_tokens(_prompt(generator, i)) == row["input_length"], f"row {i}"
        assert _max_tokens(generator, i) == row["output_length"], f"row {i}"
        request = _request(generator, i)
        if isinstance(request, ChatCompletionAPIData):
            assert [m.role for m in request.messages] == ["user"]


# Rows that share their first k hash_ids, tokenized as the server tokenizes them (special tokens included).
# Expects the first k * 16 token ids to be equal, and the 16 after them to differ.
def test_shared_leading_hash_ids_give_equal_leading_tokens(tmp_path: Path, bpe: CustomTokenizer, corpus: Path) -> None:
    generator = _generator(_trace(tmp_path / "trace.jsonl"), bpe, corpus)
    ids = [bpe.get_tokenizer().encode(_prompt(generator, i)) for i in range(len(TRACE))]
    for a, b, k in SHARED:
        assert ids[a][: k * BLOCK] == ids[b][: k * BLOCK], f"rows {a} and {b} share {k} hash_ids"
        assert ids[a][k * BLOCK :][:BLOCK] != ids[b][k * BLOCK :][:BLOCK], f"rows {a} and {b} agree past block {k}"


# Rows that share no hash_id, including two with hash_ids []. Expects their first 16 tokens to differ.
def test_rows_sharing_no_hash_id_differ_from_the_first_block(tmp_path: Path, bpe: CustomTokenizer, corpus: Path) -> None:
    generator = _generator(_trace(tmp_path / "trace.jsonl"), bpe, corpus)
    ids = [bpe.get_tokenizer().encode(_prompt(generator, i)) for i in range(len(TRACE))]
    for a, b in DISJOINT:
        assert ids[a][:BLOCK] != ids[b][:BLOCK], f"rows {a} and {b} share no hash_id but start alike"


# Row 0 is ten whole blocks, [0..7, 100, 101] at 160 tokens. Expects its prompt to re-tokenize to exactly those
# blocks' corpus tokens in order: no merge across a block boundary and nothing changed at the end.
def test_whole_blocks_re_tokenize_to_their_corpus_tokens(tmp_path: Path, bpe: CustomTokenizer, corpus: Path) -> None:
    generator = _generator(_trace(tmp_path / "trace.jsonl"), bpe, corpus)
    blocks = [generator._block_tokens(h, first=position == 0) for position, h in enumerate(TRACE[0]["hash_ids"])]
    assert bpe.get_tokenizer().encode(_prompt(generator, 0), add_special_tokens=False) == sum(blocks, [])


# The same trace in two generators, one pickled and unpickled as a worker process receives it, materializing rows
# in opposite orders. Expects the same prompt per row: nothing depends on the worker or on what it built before.
def test_prompts_do_not_depend_on_the_worker(tmp_path: Path, bpe: CustomTokenizer, corpus: Path) -> None:
    trace = _trace(tmp_path / "trace.jsonl")
    parent = _generator(trace, bpe, corpus)
    worker = pickle.loads(pickle.dumps(parent))
    forward = [_prompt(parent, i) for i in range(len(TRACE))]
    backward = [_prompt(worker, i) for i in reversed(range(len(TRACE)))]
    assert forward == backward[::-1]


# Base seeds 42 and 43 over the same trace. Expects different text for every row with a prompt.
def test_the_base_seed_changes_the_text(tmp_path: Path, bpe: CustomTokenizer, corpus: Path) -> None:
    trace = _trace(tmp_path / "trace.jsonl")
    one, other = _generator(trace, bpe, corpus, seed=42), _generator(trace, bpe, corpus, seed=43)
    for i, row in enumerate(TRACE):
        if row["input_length"] > 1:
            assert _prompt(one, i) != _prompt(other, i), f"row {i}"


# get_data under a constant or poisson load (data.trace alone): indexes 0, 1, 2, ... Expects the rows in file
# order, max_tokens 8, 16, 12, ..., then row 0 again after the last row; the request count is the row count.
def test_rows_are_handed_out_in_file_order(tmp_path: Path, bpe: CustomTokenizer, corpus: Path) -> None:
    generator = _generator(_trace(tmp_path / "trace.jsonl"), bpe, corpus)
    data = generator.get_data()
    indexes = [next(data) for _ in range(len(TRACE) + 1)]
    assert [d.data_index for d in indexes if isinstance(d, LazyLoadInferenceAPIData)] == list(range(len(TRACE) + 1))
    outputs = [_max_tokens(generator, d.data_index) for d in indexes if isinstance(d, LazyLoadInferenceAPIData)]
    assert outputs == [row["output_length"] for row in TRACE] + [TRACE[0]["output_length"]]
    assert generator.get_request_count() == len(TRACE)


class _NumberTokenizer(CustomTokenizer):
    """One token per number: '1012 7 1040' is three. With merged set, that number counts 0, as if the tokenizer
    joined it to the one before; with split set, that number counts 2."""

    def __init__(self, directory: Path, bos: bool = False, merged: str = "", split: str = "") -> None:
        vocab = {"<s>": 0, "[UNK]": 1, **{str(n): n + 2 for n in range(7000)}}
        tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        super().__init__(_save(tokenizer, directory, bos))
        self.merged = merged
        self.split = split

    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        words = text.split()
        extra = words.count(self.split) - words.count(self.merged)
        return super().count_tokens(text, add_special_tokens) + extra


# A corpus of distinct numbers 1000..5999, with the merged (7) or split (8) number every 10th position.
@pytest.fixture
def numbers(tmp_path: Path) -> Path:
    path = tmp_path / "numbers.txt"
    path.write_text(" ".join(str(n if n % 10 else (7 if n % 20 else 8)) for n in range(1000, 6000)))
    return path


# Rows [5, 6] and [5, 9] and [4, 6], 32 tokens each, through a tokenizer that adds a BOS. Expects block k to fill
# server tokens [k * 16, (k + 1) * 16): rows 0 and 1 share tokens 0-15 and differ at 16, rows 0 and 2 share 16-31.
def test_the_first_block_makes_room_for_the_bos(tmp_path: Path) -> None:
    rows = [Row(timestamp=0, input_length=32, output_length=1, hash_ids=h) for h in ([5, 6], [5, 9], [4, 6])]
    corpus = tmp_path / "distinct.txt"
    corpus.write_text(" ".join(str(n) for n in range(1000, 6000)))
    tokenizer = _NumberTokenizer(tmp_path, bos=True)
    generator = _generator(_trace(tmp_path / "trace.jsonl", rows), tokenizer, corpus)
    ids = [tokenizer.get_tokenizer().encode(_prompt(generator, i)) for i in range(3)]
    assert [len(i) for i in ids] == [32, 32, 32]
    assert ids[0][:16] == ids[1][:16] and ids[0][16] != ids[1][16]
    assert ids[0][16:] == ids[2][16:] and ids[0][:16] != ids[2][:16]


# A tokenizer that counts 7 as no token or 8 as two, so a measured prompt is short or long. Expects every prompt to
# be fixed at its end to the exact length, and rows 0 and 1 to keep their 8 shared blocks as the same text.
@pytest.mark.parametrize("merged, split", [("7", ""), ("", "8")])
def test_merges_and_splits_are_fixed_at_the_end(tmp_path: Path, numbers: Path, merged: str, split: str) -> None:
    tokenizer = _NumberTokenizer(tmp_path, merged=merged, split=split)
    generator = _generator(_trace(tmp_path / "trace.jsonl"), tokenizer, numbers)
    prompts = [_prompt(generator, i) for i in range(len(TRACE))]
    assert [tokenizer.count_tokens(p) for p in prompts] == [row["input_length"] for row in TRACE]
    assert prompts[0].split()[: 8 * BLOCK] == prompts[1].split()[: 8 * BLOCK]


# input_length 0 and 1 through a tokenizer that adds a BOS. Expects 0 to give an empty prompt, and 1 to fail at
# start, naming the request: the BOS alone fills it.
def test_lengths_the_bos_leaves_no_room_for(tmp_path: Path, numbers: Path) -> None:
    tokenizer = _NumberTokenizer(tmp_path, bos=True)
    empty = Row(timestamp=0, input_length=0, output_length=4, hash_ids=[])
    assert _prompt(_generator(_trace(tmp_path / "empty.jsonl", [empty]), tokenizer, numbers), 0) == ""
    one = Row(timestamp=5, input_length=1, output_length=4, hash_ids=[3])
    with pytest.raises(ValueError, match="request 2 has input_length 1, which the 1 special token"):
        _generator(_trace(tmp_path / "one.jsonl", [empty, one]), tokenizer, numbers)


# Corpus 1000..1049 (50 tokens) and a row of 120 tokens with no hash_ids. Expects the tail to wrap around the corpus:
# 120 tokens, every one a corpus number.
def test_a_tail_longer_than_the_corpus_wraps(tmp_path: Path) -> None:
    corpus = tmp_path / "short.txt"
    corpus.write_text(" ".join(str(n) for n in range(1000, 1050)))
    tokenizer = _NumberTokenizer(tmp_path)
    row = Row(timestamp=0, input_length=120, output_length=1, hash_ids=[])
    words = _prompt(_generator(_trace(tmp_path / "t.jsonl", [row]), tokenizer, corpus), 0).split()
    assert len(words) == 120 and set(words) <= {str(n) for n in range(1000, 1050)}


# Corpus 3000..3999 passed as corpus_path. Expects every prompt word to come from it; an empty corpus is rejected.
def test_prompts_come_from_the_given_corpus(tmp_path: Path) -> None:
    corpus = tmp_path / "mine.txt"
    corpus.write_text(" ".join(str(n) for n in range(3000, 4000)))
    tokenizer = _NumberTokenizer(tmp_path)
    generator = _generator(_trace(tmp_path / "t.jsonl"), tokenizer, corpus)
    words = {w for i in range(len(TRACE)) for w in _prompt(generator, i).split()}
    assert words <= {str(n) for n in range(3000, 4000)}
    empty = tmp_path / "empty.txt"
    empty.write_text("")
    with pytest.raises(ValueError, match="empty.txt tokenized to nothing"):
        _generator(_trace(tmp_path / "t.jsonl"), tokenizer, empty)


# Corpus 3000..3999 set as data.corpus_file_path, with no corpus_path, as the synthetic, weka and tracelab generators
# read it. Expects every prompt word to come from it, and a path to no file to fail naming the path.
def test_prompts_come_from_data_corpus_file_path(tmp_path: Path) -> None:
    corpus = tmp_path / "mine.txt"
    corpus.write_text(" ".join(str(n) for n in range(3000, 4000)))
    tokenizer = _NumberTokenizer(tmp_path)
    trace = TraceConfig(file=str(_trace(tmp_path / "t.jsonl")), format=TraceFormat.MOONCAKE, block_size=BLOCK)

    def build(path: Path) -> MooncakeTraceDataGenerator:
        data = DataConfig(type=DataGenType.Random, trace=trace, corpus_file_path=str(path))
        return MooncakeTraceDataGenerator(APIConfig(type=APIType.Completion), data, tokenizer, seed=42)

    generator = build(corpus)
    words = {w for i in range(len(TRACE)) for w in _prompt(generator, i).split()}
    assert words <= {str(n) for n in range(3000, 4000)}
    with pytest.raises(FileNotFoundError, match="missing.txt"):
        build(tmp_path / "missing.txt")


# The end step asked for 5 tokens fewer than a 3-token prompt measures (a BOS or a merge counts toward the measured
# length but is not in the token list). Expects no tokens left, as generate_random_exact_length_text returns, not the
# first token, which a negative slice end would keep.
def test_trimming_more_than_the_prompt_holds_leaves_nothing(
    tmp_path: Path, numbers: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trimmed: List[Optional[List[int]]] = []

    def converge(
        tokenizer: CustomTokenizer,
        target_len: int,
        tokens: List[int],
        adjust: Callable[[List[int], int, int], Optional[List[int]]],
    ) -> Tuple[str, List[int]]:
        trimmed.append(adjust([1, 2, 3], target_len + 5, target_len))
        return "", []

    monkeypatch.setattr(mooncake_datagen, "converge_to_exact_length_text", converge)
    _prompt(_generator(_trace(tmp_path / "t.jsonl"), _NumberTokenizer(tmp_path), numbers), 0)
    assert trimmed == [[]]


# No base seed. Expects the prompts of base seed 0.
def test_no_seed_is_seed_zero(tmp_path: Path, numbers: Path) -> None:
    tokenizer = _NumberTokenizer(tmp_path)
    trace = _trace(tmp_path / "t.jsonl")
    data = DataConfig(
        type=DataGenType.Random, trace=TraceConfig(file=str(trace), format=TraceFormat.MOONCAKE, block_size=BLOCK)
    )
    unseeded = MooncakeTraceDataGenerator(APIConfig(type=APIType.Completion), data, tokenizer, corpus_path=numbers)
    seeded = _generator(trace, tokenizer, numbers, seed=0)
    assert [_prompt(unseeded, i) for i in range(len(TRACE))] == [_prompt(seeded, i) for i in range(len(TRACE))]


# Start maps over 1 to 40 positions (multiples of the multiplier's factors included). Expects keys 0..n-1 to land on
# n distinct positions, a seed to shift them, and no positions at all to be rejected.
def test_start_maps_are_one_to_one() -> None:
    for size in range(1, 41):
        positions = np.arange(100, 100 + size)
        starts = _Starts(positions, seed=7, salt="block")
        assert sorted(starts(key) for key in range(size)) == positions.tolist()
    seven, eight = _Starts(np.arange(40), seed=7, salt="block"), _Starts(np.arange(40), seed=8, salt="block")
    assert [seven(k) for k in range(40)] != [eight(k) for k in range(40)]
    with pytest.raises(ValueError, match="no tail run"):
        _Starts(np.arange(0), seed=7, salt="tail")


# input_distribution, output_distribution or neither set next to the trace. Expects the "Ignoring" line only when
# one is set, since the trace sets the lengths; the generator takes distributions and no shared prefix.
@pytest.mark.parametrize("field", ["input_distribution", "output_distribution", None])
def test_distributions_are_ignored_with_a_note(
    tmp_path: Path, numbers: Path, caplog: pytest.LogCaptureFixture, field: Optional[str]
) -> None:
    lengths = {field: Distribution(min=1, max=10, mean=5, std_dev=1)} if field else {}
    trace = TraceConfig(file=str(_trace(tmp_path / "t.jsonl")), format=TraceFormat.MOONCAKE, block_size=BLOCK)
    data = DataConfig(type=DataGenType.Random, trace=trace, **lengths)
    with caplog.at_level(logging.INFO):
        generator = MooncakeTraceDataGenerator(
            APIConfig(type=APIType.Completion), data, _NumberTokenizer(tmp_path), corpus_path=numbers
        )
    assert ("Ignoring input and output distributions" in caplog.text) == (field is not None)
    assert generator.is_io_distribution_supported() and not generator.is_shared_prefix_supported()


# data.use_chat_template with the Mooncake format. Expects a ValueError: the template would sit before the blocks.
def test_rejects_use_chat_template(tmp_path: Path, numbers: Path) -> None:
    data = DataConfig(
        type=DataGenType.Random,
        use_chat_template=True,
        trace=TraceConfig(file=str(_trace(tmp_path / "t.jsonl")), format=TraceFormat.MOONCAKE),
    )
    with pytest.raises(ValueError, match="use_chat_template is not supported"):
        MooncakeTraceDataGenerator(APIConfig(type=APIType.Completion), data, _NumberTokenizer(tmp_path), corpus_path=numbers)


# A trace file with no rows. Expects a ValueError naming the file.
def test_rejects_an_empty_trace(tmp_path: Path, numbers: Path) -> None:
    with pytest.raises(ValueError, match="empty.jsonl has no rows"):
        _generator(_trace(tmp_path / "empty.jsonl", []), _NumberTokenizer(tmp_path), numbers)


# The generator built for an AzurePublicDataset trace. Expects a ValueError: it reads only the Mooncake format.
def test_rejects_another_trace_format(tmp_path: Path, numbers: Path) -> None:
    data = DataConfig(type=DataGenType.Random, trace=TraceConfig(file="t.csv", format=TraceFormat.AZURE_PUBLIC_DATASET))
    with pytest.raises(ValueError, match="needs data.trace with format Mooncake"):
        MooncakeTraceDataGenerator(APIConfig(type=APIType.Completion), data, _NumberTokenizer(tmp_path), corpus_path=numbers)
