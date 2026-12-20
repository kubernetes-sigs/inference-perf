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
"""Prompts for a Mooncake trace (data.type random with data.trace.format Mooncake).

A Mooncake row records no text, only lengths and hash_ids: the ids of the prompt's blocks of block_size
tokens, numbered across the whole trace. The prompt is built from token runs of a corpus (data.corpus_file_path,
by default the Shakespeare text the weka replay reads):

- A hash_id is a fixed run of block_size tokens, picked from (load.base_seed, hash_id) alone, so requests
  with equal leading hash_ids send equal leading tokens, from any worker process.
- A block starts and ends on a word boundary, so the tokenizer does not merge tokens across blocks.
- The first block is shorter by the special tokens the tokenizer adds (a BOS), so block k covers prompt
  tokens [k * block_size, (k + 1) * block_size).
- Tokens past the named blocks are a run picked from (load.base_seed, line number), so they differ
  between requests.
- The end is then trimmed or extended until the prompt tokenizes to input_length, counted with special
  tokens as data.type random counts it. With a tokenizer that re-encodes the corpus as it encoded it, that
  touches only a cut block or the tail: whole blocks already measure block_size.
"""

import hashlib
import logging
import math
from pathlib import Path
from typing import Generator, List, Optional

import numpy as np
from transformers import PreTrainedTokenizerBase

from inference_perf.apis import (
    ChatCompletionAPIData,
    ChatMessage,
    CompletionAPIData,
    InferenceAPIData,
    LazyLoadInferenceAPIData,
)
from inference_perf.config import APIConfig, APIType, DataConfig, TraceFormat
from inference_perf.utils.custom_tokenizer import CustomTokenizer
from inference_perf.utils.trace_reader import MooncakeRow, MooncakeTraceReader
from ..base import DataGenerator, LazyLoadDataMixin
from ..datagen_utils import converge_to_exact_length_text

logger = logging.getLogger(__name__)

DEFAULT_CORPUS = Path(__file__).resolve().parents[2] / "assets" / "shakespeare.txt"

# Multiplier of the map from a key to a start position: an odd constant spreads consecutive keys
# (Mooncake numbers hash_ids in order of first use) across the corpus.
_STEP = 2654435761
# converge_to_exact_length_text gives up after 20 attempts; a fill run is picked from (line, attempt).
_MAX_ATTEMPTS = 20


class _Starts:
    """Corpus positions a run may start at, and an affine map from a key onto them: distinct keys below
    len(positions) get distinct positions, and the seed shifts the map."""

    def __init__(self, positions: np.ndarray, seed: int, salt: str) -> None:
        if len(positions) == 0:
            raise ValueError(f"The prompt corpus has no {salt} run that starts and ends on a word boundary.")
        self.positions = positions
        size = len(positions)
        step = _STEP % size
        while math.gcd(step, size) != 1:
            step += 1
        self.step = step
        self.shift = int.from_bytes(hashlib.sha256(f"{seed}:{salt}".encode()).digest()[:8], "big")

    def __call__(self, key: int) -> int:
        return int(self.positions[(key * self.step + self.shift) % len(self.positions)])


def _word_starts(hf_tokenizer: PreTrainedTokenizerBase, corpus: np.ndarray) -> np.ndarray:
    """Which corpus positions start a word, plus True for the end of the corpus.

    A token starts a word when it decodes to one space and then a non-space character. It is decoded after
    the corpus's first token, since some decoders drop the leading space of a sequence's first token.
    """
    head = corpus[:1].tolist()
    head_text = str(hf_tokenizer.decode(head))
    starts: List[int] = []
    for token_id in np.unique(corpus).tolist():
        text = str(hf_tokenizer.decode(head + [token_id]))
        rest = text[len(head_text) :] if text.startswith(head_text) else ""
        if rest[:1] == " " and rest[1:2].strip():
            starts.append(token_id)
    return np.append(np.isin(corpus, np.array(starts, dtype=np.int64)), True)


class MooncakeTraceDataGenerator(DataGenerator, LazyLoadDataMixin):
    def __init__(
        self,
        api_config: APIConfig,
        config: DataConfig,
        tokenizer: Optional[CustomTokenizer],
        seed: Optional[int] = None,
        corpus_path: Optional[Path] = None,
    ) -> None:
        super().__init__(api_config, config, tokenizer)
        if self.trace is None or self.trace.format != TraceFormat.MOONCAKE:
            raise ValueError("MooncakeTraceDataGenerator needs data.trace with format Mooncake")
        if config.use_chat_template:
            raise ValueError(
                "data.use_chat_template is not supported with data.trace.format Mooncake: the template would add "
                "tokens in front of the trace's prefix blocks."
            )
        if tokenizer is None:
            raise ValueError("Tokenizer is required for data.trace.format Mooncake")
        if config.input_distribution is not None or config.output_distribution is not None:
            logger.info(f"Ignoring input and output distributions configurations as trace file {self.trace.file} is provided")

        self.block_size = self.trace.block_size
        self.rows: List[MooncakeRow] = MooncakeTraceReader(self.block_size).load_rows(Path(self.trace.file))
        if not self.rows:
            raise ValueError(f"Mooncake trace {self.trace.file} has no rows")

        hf_tokenizer = tokenizer.get_tokenizer()
        if corpus_path is not None:
            path = corpus_path
        elif config.corpus_file_path:
            path = Path(config.corpus_file_path)
        else:
            path = DEFAULT_CORPUS
        if not path.is_file():
            raise FileNotFoundError(f"Prompt corpus file not found: {path}")
        self.corpus = np.asarray(hf_tokenizer.encode(path.read_text(encoding="utf-8"), add_special_tokens=False), np.int64)
        if len(self.corpus) == 0:
            raise ValueError(f"Prompt corpus {path} tokenized to nothing")
        boundary = _word_starts(hf_tokenizer, self.corpus)
        sample = str(hf_tokenizer.decode(self.corpus[:16].tolist()))
        # A BOS (or any other special token the tokenizer adds) counts toward input_length, as in data.type random.
        self.special_tokens = tokenizer.count_tokens(sample) - tokenizer.count_tokens(sample, add_special_tokens=False)
        self.first_block_size = max(self.block_size - self.special_tokens, 0)
        for index, row in enumerate(self.rows):
            if 0 < row.input_length <= self.special_tokens:
                raise ValueError(
                    f"Mooncake trace {self.trace.file}: request {index + 1} has input_length {row.input_length}, which "
                    f"the {self.special_tokens} special token(s) the tokenizer adds already fill"
                )
        base_seed = seed if seed is not None else 0
        self._block_starts = _Starts(self._clean_starts(boundary, self.block_size), base_seed, "block")
        self._first_block_starts = _Starts(self._clean_starts(boundary, self.first_block_size), base_seed, "first block")
        word_starts = np.flatnonzero(boundary[:-1])
        self._tail_starts = _Starts(word_starts, base_seed, "tail")
        self._fill_starts = _Starts(word_starts, base_seed, "fill")

    def _clean_starts(self, boundary: np.ndarray, n: int) -> np.ndarray:
        """Positions where a run of n tokens starts on a word and the token after it starts one too."""
        size = len(self.corpus)
        if n <= 0:
            return np.zeros(1, dtype=np.int64)
        return np.flatnonzero(boundary[: max(size - n + 1, 0)] & boundary[n:])

    def _run(self, start: int, n: int) -> List[int]:
        """n corpus tokens from start, wrapping at the end of the corpus."""
        tokens: List[int] = np.take(self.corpus, np.arange(start, start + n), mode="wrap").tolist()
        return tokens

    def _block_tokens(self, hash_id: int, first: bool) -> List[int]:
        if first:
            return self._run(self._first_block_starts(hash_id), self.first_block_size)
        return self._run(self._block_starts(hash_id), self.block_size)

    def _prompt(self, line_index: int, row: MooncakeRow) -> str:
        if self.tokenizer is None:
            raise ValueError("Tokenizer is required for data.trace.format Mooncake")
        budget = max(row.input_length - self.special_tokens, 0)
        tokens: List[int] = []
        for position, hash_id in enumerate(row.hash_ids):
            if len(tokens) >= budget:
                break
            tokens.extend(self._block_tokens(hash_id, first=position == 0))
        tokens = tokens[:budget]
        if budget > len(tokens):
            tokens.extend(self._run(self._tail_starts(line_index), budget - len(tokens)))

        seen: List[int] = []

        def adjust(current: List[int], current_len: int, target_len: int) -> Optional[List[int]]:
            # Re-tokenizing can merge a token with its neighbour, so when a length repeats, or the text ends in
            # a partial character (a call at the target length), the last token goes and a run picked from
            # (line, attempt) replaces it. Only the end changes, so the leading blocks are the last to.
            stuck = current_len == target_len or current_len in seen
            seen.append(current_len)
            if stuck and current:
                current, current_len = current[:-1], current_len - 1
            if current_len < target_len:
                fill = self._fill_starts(line_index * _MAX_ATTEMPTS + len(seen))
                return current + self._run(fill, target_len - current_len)
            # More tokens over the target than there are in current (a BOS counts but is not in current): none left.
            return current[: max(len(current) - (current_len - target_len), 0)]

        text, _ = converge_to_exact_length_text(self.tokenizer, row.input_length, tokens, adjust)
        return text

    def load_lazy_data(self, data: LazyLoadInferenceAPIData) -> InferenceAPIData:
        line_index = data.data_index % len(self.rows)
        row = self.rows[line_index]
        text = self._prompt(line_index, row)
        if self.api_config.type == APIType.Completion:
            return CompletionAPIData(prompt=text, max_tokens=row.output_length)
        if self.api_config.type == APIType.Chat:
            return ChatCompletionAPIData(messages=[ChatMessage(role="user", content=text)], max_tokens=row.output_length)
        raise Exception("Unsupported API type")

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        i = 0
        while True:
            yield LazyLoadInferenceAPIData(data_index=i)
            i += 1

    def get_request_count(self) -> int:
        return len(self.rows)

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Completion, APIType.Chat]

    def is_io_distribution_supported(self) -> bool:
        return True

    def is_shared_prefix_supported(self) -> bool:
        return False
