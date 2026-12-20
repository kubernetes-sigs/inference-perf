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
"""Unit tests for Graphviz DOT export of replay graphs."""

from pathlib import Path

from inference_perf.datagen.replay.export_replay_graph_to_dot import escape_label, export_to_dot


# escape_label escapes embedded double quotes and newlines for DOT label strings.
def test_escape_label_escapes_quotes_and_newlines() -> None:
    assert escape_label('say "hi"\nnext') == 'say \\"hi\\"\\nnext'


# export_to_dot writes node labels, segment summaries, root/non-root fillcolors, and all six edge styles.
def test_export_to_dot_renders_nodes_segments_and_all_edge_types(tmp_path: Path) -> None:
    graph_data = {
        "source_file": "/data/traces/session_alpha.json",
        "root_event_ids": ["e0"],
        "events": {
            "e0": {
                "t_start_ms": 0.0,
                "t_end_ms": 120.5,
                "wait_ms": 0.0,
                "predecessor_event_ids": [],
                "predecessor_dependency_types": {},
                "call": {
                    "call_id": "call_0",
                    "total_input_tokens": 100,
                    "expected_output_tokens": 25,
                    "reasoning_effort": "high",
                    "input_segments": [
                        {"type": "shared", "message_count": 2, "token_count": 60},
                        {"type": "output", "message_count": 1, "token_count": 15},
                        {"type": "unique", "message_count": 1, "token_count": 25},
                    ],
                },
            },
            "e1": {
                "t_start_ms": 200.0,
                "t_end_ms": 350.0,
                "wait_ms": 80.0,
                "predecessor_event_ids": ["e0", "p_tid", "p_sp", "p_ct", "p_dc", "p_tmp"],
                "predecessor_dependency_types": {
                    "e0": "full_match",
                    "p_tid": "tool_call_ids_matched",
                    "p_sp": "split_parts_matched",
                    "p_ct": "content_and_split_tools_match",
                    "p_dc": "drop_content_split_parts",
                },
                "call": {
                    "call_id": "call_1",
                    "total_input_tokens": 200,
                    "expected_output_tokens": 40,
                    "input_segments": [],
                },
            },
        },
    }
    output_file = tmp_path / "graph.dot"
    export_to_dot(graph_data, str(output_file))

    dot = output_file.read_text(encoding="utf-8")
    assert 'label="Replay Graph\\n2 events\\nSource: session_alpha.json";' in dot
    assert (
        '"e0" [label="call_0\\n(e0)\\nStart: 0ms\\ni.token: 100 | o.token: 25\\nDuration: 120.5ms\\nreasoning_effort=high\\nshared:2m/60t | output:15t | unq:1m/25t", fillcolor=lightgreen];'
        in dot
    )
    assert (
        '"e1" [label="call_1\\n(e1)\\nStart: 200ms\\nWait: 80ms\\ni.token: 200 | o.token: 40\\nDuration: 150.0ms\\nshared:0m/0t | output:0t | unq:0m/0t", fillcolor=lightblue];'
        in dot
    )
    assert '"e0" -> "e1" [style=bold, color=blue, label="FM +80ms"];' in dot
    assert '"p_tid" -> "e1" [style=bold, color=cyan, label="TID +80ms"];' in dot
    assert '"p_sp" -> "e1" [style=bold, color=green, label="SP +80ms"];' in dot
    assert '"p_ct" -> "e1" [style=bold, color=purple, label="CT +80ms"];' in dot
    assert '"p_dc" -> "e1" [style=bold, color=orange, label="DC +80ms"];' in dot
    assert '"p_tmp" -> "e1" [style=bold, color=black, label="T +80ms"];' in dot


# When source_file is empty and wait_ms is zero, title omits Source and edges omit the wait suffix.
def test_export_to_dot_omits_optional_source_and_zero_wait(tmp_path: Path) -> None:
    graph_data = {
        "root_event_ids": ["r0"],
        "events": {
            "r0": {
                "t_start_ms": 0.0,
                "t_end_ms": 10.0,
                "wait_ms": 0.0,
                "predecessor_event_ids": ["r_prev"],
                "predecessor_dependency_types": {"r_prev": "full_match"},
                "call": {"call_id": "c0", "total_input_tokens": 5, "expected_output_tokens": 2},
            }
        },
    }
    output_file = tmp_path / "minimal.dot"
    export_to_dot(graph_data, str(output_file))

    dot = output_file.read_text(encoding="utf-8")
    assert 'label="Replay Graph\\n1 events";' in dot
    assert "Source:" not in dot
    assert '"r_prev" -> "r0" [style=bold, color=blue, label="FM"];' in dot
