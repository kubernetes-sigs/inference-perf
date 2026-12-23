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
"""Tests that the replay graph CLIs print under a non-UTF-8 stdout and name a Windows source path."""

import io
import json
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

from inference_perf.config.datagen.config import DataGenType
from inference_perf.datagen.replay import otel_trace_to_replay_graph
from inference_perf.datagen.replay.export_replay_graph_to_dot import export_to_dot
from inference_perf.datagen.replay.otel_trace_to_replay_graph import (
    build_graph,
    build_raw_calls,
    print_graph,
    write_stdout_as_utf8,
)
from inference_perf.datagen.replay.replay_graph_types import ReplayGraph
from inference_perf.datagen.synthetic_agentic import synthetic_agentic_to_replay_graph


# The three-call example trace that docs/otel_trace_replay.md inspects with --summary.
def _simple_chain_trace() -> Path:
    return Path(__file__).resolve().parents[4] / "examples" / "otel" / "test_traces" / "simple" / "simple_chain.json"


# Replaces sys.stdout with a cp1252 text stream, as a redirected stdout is on most Windows hosts.
# Returns the byte buffer behind it; cp1252 has no box-drawing characters and no emoji.
def _cp1252_stdout(monkeypatch: pytest.MonkeyPatch) -> io.BytesIO:
    buffer = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(buffer, encoding="cp1252"))
    return buffer


# Flushes the replaced sys.stdout and decodes what was written to it as UTF-8.
def _written(buffer: io.BytesIO) -> str:
    sys.stdout.flush()
    return buffer.getvalue().decode("utf-8")


# The OTel CLI with --summary and --vis_output on a cp1252 stdout: it used to raise UnicodeEncodeError
# at the summary's first box. Now the boxes and the DOT notice are written as UTF-8.
def test_otel_cli_prints_summary_and_dot_notice_on_cp1252_stdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    argv = ["otel_trace_to_replay_graph", "--input", str(_simple_chain_trace()), "--output", str(tmp_path / "graph.json")]
    monkeypatch.setattr(sys, "argv", [*argv, "--summary", "--vis_output", str(tmp_path / "graph.dot")])
    buffer = _cp1252_stdout(monkeypatch)

    otel_trace_to_replay_graph.main()

    output = _written(buffer)
    assert "source: simple_chain.json" in output
    assert output.count("\u2554\u2550\u2550 EVENT ") == 3
    assert "\U0001f4ca Graph visualization saved to:" in output
    assert len(json.loads((tmp_path / "graph.json").read_text(encoding="utf-8"))["events"]) == 3


# The synthetic agentic CLI with --summary and --vis_output on a cp1252 stdout, with the config, tokenizer
# and graph builder stubbed out: the three event boxes of the stub graph and the DOT notice are written as UTF-8.
def test_synthetic_cli_prints_summary_and_dot_notice_on_cp1252_stdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spans = json.loads(_simple_chain_trace().read_text(encoding="utf-8"))["spans"]
    graph = build_graph(build_raw_calls(spans)[0], source_file="synthetic")
    config = Mock()
    config.data.type = DataGenType.SyntheticAgentic
    config.data.synthetic_agentic.theme_mix = {"generic": 1.0}
    monkeypatch.setattr(synthetic_agentic_to_replay_graph, "read_config", Mock(return_value=config))
    monkeypatch.setattr(synthetic_agentic_to_replay_graph, "CustomTokenizer", Mock())
    monkeypatch.setattr(synthetic_agentic_to_replay_graph, "build_graph_for_session", Mock(return_value=graph))
    argv = ["synthetic_agentic_to_replay_graph", "--config", "config.yml", "--output", str(tmp_path / "graph.json")]
    monkeypatch.setattr(sys, "argv", [*argv, "--summary", "--vis_output", str(tmp_path / "graph.dot")])
    buffer = _cp1252_stdout(monkeypatch)

    synthetic_agentic_to_replay_graph.main()

    output = _written(buffer)
    assert "source: synthetic" in output
    assert output.count("\u2554\u2550\u2550 EVENT ") == 3
    assert "\U0001f4ca Graph visualization saved to:" in output


# --help on an ASCII stdout: the epilog is the module docstring, whose dashes ASCII cannot encode, so
# stdout has to be UTF-8 before the arguments are parsed.
@pytest.mark.parametrize("cli", [otel_trace_to_replay_graph, synthetic_agentic_to_replay_graph])
def test_cli_prints_help_on_ascii_stdout(cli: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", [cli.__name__, "--help"])
    buffer = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(buffer, encoding="ascii"))

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    epilog = cli.__doc__ or ""
    assert exit_info.value.code == 0
    assert not epilog.isascii()
    assert epilog.strip() in _written(buffer).replace("\r\n", "\n")


# A stdout that is not a TextIOWrapper, such as a StringIO a caller captures into, has no reconfigure():
# it is left as it is and still takes the summary's characters.
def test_write_stdout_as_utf8_leaves_a_stream_without_reconfigure(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stream)

    write_stdout_as_utf8()
    print("\u2554\u2550\u2550 EVENT")

    assert sys.stdout is stream
    assert stream.getvalue() == "\u2554\u2550\u2550 EVENT\n"


# A graph built from C:\traces\session_alpha.json: the summary title names session_alpha.json, not the whole path.
def test_print_graph_names_the_file_of_a_windows_source_path(capsys: pytest.CaptureFixture[str]) -> None:
    print_graph(ReplayGraph(events={}, root_event_ids=[], source_file="C:\\traces\\session_alpha.json"))

    assert "REPLAY GRAPH   0 events   source: session_alpha.json\n" in capsys.readouterr().out


# The same Windows path in a graph JSON: the DOT title names session_alpha.json. The whole path used to
# go into the label, where DOT reads each backslash as the start of an escape.
def test_export_to_dot_names_the_file_of_a_windows_source_path(tmp_path: Path) -> None:
    output_file = tmp_path / "graph.dot"
    export_to_dot({"source_file": "C:\\traces\\session_alpha.json", "events": {}}, str(output_file))

    assert 'label="Replay Graph\\n0 events\\nSource: session_alpha.json";' in output_file.read_text(encoding="utf-8")
