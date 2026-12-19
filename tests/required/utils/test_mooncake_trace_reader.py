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
"""Unit tests for MooncakeTraceReader: row parsing, the rejection rules, and timestamp zero-shifting."""

import gzip
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import pytest
from pydantic import ValidationError

from inference_perf.config import TraceConfig, TraceFormat
from inference_perf.loadgen.load_timer import TraceReplayLoadTimer
from inference_perf.utils.trace_reader import MooncakeRow, MooncakeTraceReader

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd

ROWS: List[Dict[str, object]] = [
    {"timestamp": 27482, "input_length": 6955, "output_length": 52, "hash_ids": list(range(46, 60))},
    {"timestamp": 30535, "input_length": 6472, "output_length": 26, "hash_ids": list(range(46, 52)) + [60, 61]},
    {"timestamp": 32426, "input_length": 100, "output_length": 1, "hash_ids": []},
]


# Writes one JSON object per line, as Mooncake's traces are laid out.
def _write(path: Path, rows: Sequence[object]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


# The three rows above, with a blank line between the first two. Expects three MooncakeRows in file order.
def test_rows_are_read_in_file_order(tmp_path: Path) -> None:
    trace = tmp_path / "trace.jsonl"
    trace.write_text(json.dumps(ROWS[0]) + "\n\n" + json.dumps(ROWS[1]) + "\n" + json.dumps(ROWS[2]) + "\n")
    rows = MooncakeTraceReader().load_rows(trace)
    assert rows == [
        MooncakeRow(27482, 6955, 52, tuple(range(46, 60))),
        MooncakeRow(30535, 6472, 26, tuple(range(46, 52)) + (60, 61)),
        MooncakeRow(32426, 100, 1, ()),
    ]


# Timestamps 27482, 30535 and 32426 ms. Expects offsets 0, 3.053 and 4.944 s next to each row's lengths.
def test_load_traces_shifts_the_earliest_timestamp_to_zero(tmp_path: Path) -> None:
    traces = MooncakeTraceReader().load_traces(_write(tmp_path / "trace.jsonl", ROWS))
    assert traces == [(0.0, 6955, 52), (3.053, 6472, 26), (4.944, 100, 1)]


# The earliest timestamp (1000 ms) is on the second line, not the first. Expects offsets 0.5, 0 and 2 s in file order.
def test_zero_is_the_earliest_timestamp_not_the_first_line(tmp_path: Path) -> None:
    rows = [{**ROWS[2], "timestamp": t} for t in (1500, 1000, 3000)]
    assert [t for t, _, _ in MooncakeTraceReader().load_traces(_write(tmp_path / "trace.jsonl", rows))] == [0.5, 0.0, 2.0]


# A trace with no rows. Expects no send times.
def test_an_empty_trace_has_no_send_times(tmp_path: Path) -> None:
    assert MooncakeTraceReader().load_traces(_write(tmp_path / "trace.jsonl", [])) == []


# The trace replay timer started at 100.0 over the three rows. Expects sends at 100, 103.053 and 104.944.
def test_trace_replay_timer_sends_at_the_recorded_offsets(tmp_path: Path) -> None:
    timer = TraceReplayLoadTimer(MooncakeTraceReader(), _write(tmp_path / "trace.jsonl", ROWS))
    assert list(timer.start_timer(initial=100.0)) == pytest.approx([100.0, 103.053, 104.944])


# The same rows gzip-compressed as trace.jsonl.gz. Expects the same three rows.
def test_reads_a_gzip_trace(tmp_path: Path) -> None:
    trace = tmp_path / "trace.jsonl.gz"
    with gzip.open(trace, "wt", encoding="utf-8") as f:
        f.write("".join(json.dumps(row) + "\n" for row in ROWS))
    assert [row.input_length for row in MooncakeTraceReader().load_rows(trace)] == [6955, 6472, 100]


# The same rows zstd-compressed as trace.jsonl.zst. Expects the same three rows.
def test_reads_a_zstd_trace(tmp_path: Path) -> None:
    trace = tmp_path / "trace.jsonl.zst"
    with zstd.open(trace, "wt", encoding="utf-8") as f:
        f.write("".join(json.dumps(row) + "\n" for row in ROWS))
    assert [row.input_length for row in MooncakeTraceReader().load_rows(trace)] == [6955, 6472, 100]


# stream_token_entries over the three rows. Expects (input_length, output_length) per row.
def test_stream_token_entries_yields_the_lengths(tmp_path: Path) -> None:
    entries = list(MooncakeTraceReader().stream_token_entries(_write(tmp_path / "trace.jsonl", ROWS)))
    assert entries == [(6955, 52), (6472, 26), (100, 1)]


GOOD: Dict[str, object] = {"timestamp": 0, "input_length": 1024, "output_length": 8, "hash_ids": [1, 2]}


# One bad line after a good one, so the error must name line 2. Each case breaks one rule of the trace format.
@pytest.mark.parametrize(
    "line, message",
    [
        ({k: v for k, v in GOOD.items() if k != "timestamp"}, "missing timestamp"),
        ({k: v for k, v in GOOD.items() if k != "input_length"}, "missing input_length"),
        ({k: v for k, v in GOOD.items() if k != "output_length"}, "missing output_length"),
        ({k: v for k, v in GOOD.items() if k != "hash_ids"}, "missing hash_ids"),
        ({**GOOD, "timestamp": True}, "timestamp must be a non-negative integer, got True"),
        ({**GOOD, "input_length": False}, "input_length must be a non-negative integer, got False"),
        ({**GOOD, "output_length": True}, "output_length must be a positive integer, got True"),
        ({**GOOD, "timestamp": -1}, "timestamp must be a non-negative integer, got -1"),
        ({**GOOD, "input_length": -1}, "input_length must be a non-negative integer, got -1"),
        ({**GOOD, "output_length": -1}, "output_length must be a positive integer, got -1"),
        ({**GOOD, "output_length": 0}, "output_length must be a positive integer, got 0"),
        ({**GOOD, "timestamp": 1.5}, "timestamp must be a non-negative integer, got 1.5"),
        ({**GOOD, "output_length": "8"}, "output_length must be a positive integer, got '8'"),
        ({**GOOD, "hash_ids": 1}, "hash_ids must be a list of integers, got int"),
        ({**GOOD, "hash_ids": [1, "2"]}, "hash_ids must be a list of integers, got '2' in it"),
        ({**GOOD, "hash_ids": [1, 2.0]}, "hash_ids must be a list of integers, got 2.0 in it"),
        ({**GOOD, "hash_ids": [True]}, "hash_ids must be a list of integers, got True in it"),
        ({**GOOD, "hash_ids": [1, 2, 3]}, "3 hash_ids, but input_length 1024 fills only 2 blocks of 512 tokens"),
        ([1, 2], "expected a JSON object, got list"),
    ],
)
def test_a_bad_row_fails_the_load_naming_its_line(tmp_path: Path, line: object, message: str) -> None:
    trace = _write(tmp_path / "trace.jsonl", [GOOD, line])
    with pytest.raises(ValueError, match=r"line 2: ") as excinfo:
        MooncakeTraceReader().load_rows(trace)
    assert str(excinfo.value).endswith(message)


# A line that is not JSON at all, on line 1. Expects a ValueError naming line 1.
def test_a_line_that_is_not_json_names_its_line(tmp_path: Path) -> None:
    trace = tmp_path / "trace.jsonl"
    trace.write_text("{not json\n")
    with pytest.raises(ValueError, match=r"trace.jsonl line 1: "):
        MooncakeTraceReader().load_rows(trace)


# input_length 1025 with block_size 512 fills 3 blocks (ceil), so 3 hash_ids pass and 4 fail.
def test_hash_ids_may_cover_the_last_partial_block(tmp_path: Path) -> None:
    reader = MooncakeTraceReader(block_size=512)
    ok = {**GOOD, "input_length": 1025, "hash_ids": [1, 2, 3]}
    assert reader.load_rows(_write(tmp_path / "ok.jsonl", [ok]))[0].hash_ids == (1, 2, 3)
    with pytest.raises(ValueError, match="4 hash_ids, but input_length 1025 fills only 3 blocks of 512 tokens"):
        reader.load_rows(_write(tmp_path / "bad.jsonl", [{**ok, "hash_ids": [1, 2, 3, 4]}]))


# block_size 16: input_length 40 fills 3 blocks. Expects 3 hash_ids to pass where the default 512 would allow 1.
def test_the_block_size_sets_the_hash_id_limit(tmp_path: Path) -> None:
    row = {**GOOD, "input_length": 40, "hash_ids": [7, 8, 9]}
    assert MooncakeTraceReader(block_size=16).load_rows(_write(tmp_path / "t.jsonl", [row]))[0].hash_ids == (7, 8, 9)
    with pytest.raises(ValueError, match="fills only 1 blocks of 512 tokens"):
        MooncakeTraceReader().load_rows(_write(tmp_path / "t.jsonl", [row]))


# block_size None, as the load side reads a trace for its send times: 3 hash_ids on input_length 40 load, where the
# default 512 allows 1. Expects the other rules to hold: output_length 0 still fails.
def test_no_block_size_skips_the_hash_id_limit(tmp_path: Path) -> None:
    row = {**GOOD, "input_length": 40, "hash_ids": [7, 8, 9]}
    reader = MooncakeTraceReader(block_size=None)
    assert reader.load_rows(_write(tmp_path / "t.jsonl", [row]))[0].hash_ids == (7, 8, 9)
    with pytest.raises(ValueError, match="output_length must be a positive integer, got 0"):
        reader.load_rows(_write(tmp_path / "t.jsonl", [{**row, "output_length": 0}]))


# TraceConfig with format Mooncake and no block_size. Expects the default 512; 0 and -1 are rejected.
def test_trace_config_block_size_defaults_to_512_and_must_be_positive() -> None:
    assert TraceConfig(file="t.jsonl", format=TraceFormat("Mooncake")).block_size == 512
    for bad in (0, -1):
        with pytest.raises(ValidationError):
            TraceConfig(file="t.jsonl", format=TraceFormat.MOONCAKE, block_size=bad)
