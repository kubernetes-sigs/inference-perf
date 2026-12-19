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
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import takewhile
from typing import Iterator, Optional, List, TextIO, Tuple
from pathlib import Path
import csv
import gzip
import json
import logging
import time

logger = logging.getLogger(__name__)


class TraceEntry:
    """Represents a single trace entry with timing and token information."""

    def __init__(
        self,
        timestamp: float,
        input_tokens: int,
        output_tokens: int,
        prompt: Optional[str] = None,
        completion: Optional[str] = None,
    ):
        self.timestamp = timestamp
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.prompt = prompt
        self.completion = completion


class TraceReader(ABC):
    """Abstract base class for streaming trace readers."""

    @abstractmethod
    def stream_token_entries(self, file_path: Path) -> Iterator[Tuple[int, int]]:
        """Stream trace entries one by one"""
        raise NotImplementedError

    @abstractmethod
    def load_traces(self, file_path: Path) -> List[Tuple[float, int, int]]:
        """Load traces from file."""
        raise NotImplementedError


class AzurePublicDatasetReader(TraceReader):
    """Trace reader for Azure Public Dataset format."""

    def __init__(self) -> None:
        self.timestamp_format = "%Y-%m-%d %H:%M:%S.%f"
        self.traces = None

    def load_traces(self, file_path: Path) -> List[Tuple[float, int, int]]:
        """Load traces from file into memory."""
        if self.traces is not None:
            return self.traces
        logger.info(f"Loading traces from {file_path}")
        traces = []
        start_line = 1
        initial_timestamp: float = 0
        before = time.time()
        with open(file_path, "r", encoding="utf-8") as f:
            if self.has_header(file_path):
                start_line = 2
                next(f)
            for line_num, line in enumerate(f, start_line):
                try:
                    if line.strip():  # Skip empty lines
                        entry_data = line.split(",")
                        timestamp = self.parse_timestamp(entry_data[0])
                        if line_num == start_line:
                            initial_timestamp = timestamp
                        traces.append((timestamp - initial_timestamp, int(entry_data[1].strip()), int(entry_data[2].strip())))
                except Exception as e:
                    logger.warning(f"Error processing line {line_num}: {e}")
        after = time.time()
        logger.info(f"Time taken to load traces: {after - before} seconds")
        return traces

    def stream_token_entries(self, file_path: Path) -> Iterator[Tuple[int, int]]:
        """Stream entries from AzurePublicDataset format"""
        start_line = 1
        with open(file_path, "r", encoding="utf-8") as f:
            if self.has_header(file_path):
                start_line = 2
                next(f)
            for line_num, line in enumerate(f, start_line):
                try:
                    if line.strip():  # Skip empty lines
                        entry_data = line.split(",")
                        yield int(entry_data[1].strip()), int(entry_data[2].strip())
                except Exception as e:
                    logger.warning(f"Error processing line {line_num}: {e}")

    def parse_timestamp(self, timestamp: str) -> float:
        """Parse timestamp from string to float."""

        raw_ts = timestamp.strip().strip('"')
        # Normalize to "YYYY-MM-DD HH:MM:SS.ffffff" in UTC
        ts = raw_ts.replace("T", " ").rstrip("Z").strip()
        if "." in ts:
            head, frac = ts.split(".", 1)
            # Stop at a suffix so timezone digits cannot enter the fractional seconds.
            frac_digits = "".join(takewhile(str.isdigit, frac))
            frac6 = frac_digits[:6].ljust(6, "0")
            ts_clean = f"{head}.{frac6}"
        else:
            ts_clean = f"{ts}.000000"
        return datetime.strptime(ts_clean, self.timestamp_format).replace(tzinfo=timezone.utc).timestamp()

    def has_header(self, file_path: Path) -> bool:
        """Check if the file has a header."""
        with open(file_path, "r", encoding="utf-8") as f:
            sniffer = csv.Sniffer()
            has_header = sniffer.has_header(f.read(2048))
            f.seek(0)
            return has_header


@dataclass(frozen=True)
class MooncakeRow:
    """One request of a Mooncake trace, after every field was checked."""

    timestamp_ms: int
    input_length: int
    output_length: int
    hash_ids: Tuple[int, ...]


_MOONCAKE_FIELDS = ("timestamp", "input_length", "output_length", "hash_ids")


def _open_trace(path: Path) -> TextIO:
    """Open a trace as text: a .gz with gzip, anything else through the replay readers' opener, which reads .zst."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    # Imported here: the replay package imports the data generators, and they import this module.
    from inference_perf.datagen.replay.wire_trace_converter import open_trace_text

    return open_trace_text(path)


class MooncakeTraceReader(TraceReader):
    """Trace reader for Mooncake's JSONL traces (github.com/kvcache-ai/Mooncake, FAST25-release).

    One request per line: {"timestamp": 27482, "input_length": 6955, "output_length": 52, "hash_ids": [46, 47, 48]}.
    timestamp is the arrival time in milliseconds. hash_ids name the prompt's blocks of block_size tokens, numbered
    across the whole trace: two requests with equal leading ids share that prefix. A .jsonl.gz or .jsonl.zst is read
    as it is.

    block_size None skips the check of hash_ids against input_length, for a reader that only takes the send times.
    """

    def __init__(self, block_size: Optional[int] = 512) -> None:
        self.block_size = block_size

    def load_rows(self, file_path: Path) -> List[MooncakeRow]:
        """Every row in file order. The first row that breaks a rule fails the load, naming its line."""
        rows: List[MooncakeRow] = []
        with _open_trace(file_path) as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rows.append(self._parse(json.loads(line)))
                except ValueError as e:
                    raise ValueError(f"{file_path} line {line_num}: {e}") from e
        return rows

    def _parse(self, entry: object) -> MooncakeRow:
        if not isinstance(entry, dict):
            raise ValueError(f"expected a JSON object, got {type(entry).__name__}")
        missing = [key for key in _MOONCAKE_FIELDS if key not in entry]
        if missing:
            raise ValueError(f"missing {', '.join(missing)}")
        # output_length is sent as max_tokens, and the client sends a max_tokens of 0 as unset (its default, 30)
        for key, least in (("timestamp", 0), ("input_length", 0), ("output_length", 1)):
            value = entry[key]
            # bool is an int subclass, so `true` would otherwise read as 1
            if not isinstance(value, int) or isinstance(value, bool) or value < least:
                raise ValueError(f"{key} must be a {'positive' if least else 'non-negative'} integer, got {value!r}")
        hash_ids = entry["hash_ids"]
        if not isinstance(hash_ids, list):
            raise ValueError(f"hash_ids must be a list of integers, got {type(hash_ids).__name__}")
        for hash_id in hash_ids:
            if not isinstance(hash_id, int) or isinstance(hash_id, bool):
                raise ValueError(f"hash_ids must be a list of integers, got {hash_id!r} in it")
        input_length = entry["input_length"]
        if self.block_size is not None:
            blocks = -(-input_length // self.block_size)
            if len(hash_ids) > blocks:
                raise ValueError(
                    f"{len(hash_ids)} hash_ids, but input_length {input_length} fills only {blocks} blocks of "
                    f"{self.block_size} tokens"
                )
        return MooncakeRow(entry["timestamp"], input_length, entry["output_length"], tuple(hash_ids))

    def load_traces(self, file_path: Path) -> List[Tuple[float, int, int]]:
        """(seconds after the earliest timestamp, input length, output length) per row, in file order."""
        rows = self.load_rows(file_path)
        if not rows:
            return []
        start = min(row.timestamp_ms for row in rows)
        return [((row.timestamp_ms - start) / 1000, row.input_length, row.output_length) for row in rows]

    def stream_token_entries(self, file_path: Path) -> Iterator[Tuple[int, int]]:
        """(input length, output length) per row, in file order."""
        for row in self.load_rows(file_path):
            yield row.input_length, row.output_length
