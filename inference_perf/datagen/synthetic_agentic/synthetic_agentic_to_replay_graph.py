#!/usr/bin/env python3
# Copyright 2026 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Dump a synthetic agentic workload from a config to a JSON file.

Two output formats are supported via ``--format``:

  replay (default)
    The native inference-perf replay graph JSON.  This is the synthetic
    counterpart to ``otel_trace_to_replay_graph``: instead of extracting LLM
    calls from an OTel trace it builds one synthetic per-session replay graph
    procedurally (config -> theme -> tokenizer -> build_graph_for_session) and
    serialises it to the same format understood by the replay datagen.

  sharegpt
    ToolACE-ShareGPT JSONL (one record per graph event), compatible with
    ``Beryex/ToolACE-sharegpt``.  Schema per record:
      system       – system-prompt string (extracted from the leading system message)
      tools        – JSON-encoded list of tool definitions
      conversations – list of turns with roles human / gpt / function_call / observation
      metadata – graph metadata block (event_id, predecessors, token budgets,
                       input_segments) preserved so the file can be used for replay
                       or fine-tuning auditing; ignored by standard ShareGPT readers.

Synthetic graphs are per-session and deterministic in ``(config, session_index)``;
use ``--session-index`` to select which session graph to build.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from inference_perf.config.config import read_config
from inference_perf.config.datagen.config import DataGenType
from inference_perf.datagen.replay.otel_trace_to_replay_graph import (
    graph_event_to_dict,
    graph_to_dict,
    print_graph,
    visualize_graph,
    write_stdout_as_utf8,
)
from inference_perf.datagen.replay.replay_graph_types import ReplayGraph
from inference_perf.datagen.synthetic_agentic.synthetic_agentic_datagen import build_graph_for_session
from inference_perf.datagen.synthetic_agentic.synthetic_themes import GENERIC_THEME, load_theme
from inference_perf.utils.custom_tokenizer import CustomTokenizer


def _resolve_output_successor(event_id: str, graph: ReplayGraph) -> Tuple[str, int] | None:
    """Find the successor whose ``output`` segment sources *event_id*, if any.

    Mirrors the replay-time substitution in ``replay_graph_session_datagen.py``
    (``_build_messages_with_substitution``): an ``output`` segment slot is
    filled with the SOURCE event's own materialized assistant turn. Returns
    ``(successor_event_id, offset)`` for the successor's message that covers
    this event's output slot, or ``None`` if no successor consumes it this way
    (e.g. this event is the session terminal).
    """
    for succ_id, succ in graph.events.items():
        cursor = 0
        for seg in succ.call.input_segments:
            if seg.type == "output" and seg.source_event_id == event_id:
                return succ_id, cursor
            cursor += seg.message_count
    return None


def _resolved_messages(event_id: str, graph: ReplayGraph, cache: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Return *event_id*'s messages with every placeholder slot substituted.

    Each event's own ``call.messages`` is recorded independently at
    graph-build time, so an ``output``/``async_report`` slot holds a
    ``PLACEHOLDER_*`` string even after an earlier event in the chain has
    already been resolved -- and a ``shared`` segment just re-records the
    predecessor's (still-unresolved) prefix rather than pointing back at it.
    So resolving one event requires first resolving whichever predecessor
    each of its segments draws from, recursively, exactly like a live replay
    walks the whole predecessor chain via the registry. Memoized in *cache*
    since the same predecessor is shared by many descendants (e.g. a fan-out's
    K children all share the spawn event's prefix).
    """
    if event_id in cache:
        return cache[event_id]
    event = graph.events.get(event_id)
    if event is None:
        return []
    messages = list(event.call.messages)
    input_segments = event.call.input_segments
    if input_segments:
        cursor = 0
        for seg in input_segments:
            if seg.type == "shared" and seg.source_event_id:
                source_messages = _resolved_messages(seg.source_event_id, graph, cache)
                messages[cursor : cursor + seg.message_count] = source_messages[cursor : cursor + seg.message_count]
            elif seg.type in ("output", "async_report") and seg.message_count == 1 and seg.source_event_id:
                source_event = graph.events.get(seg.source_event_id)
                if source_event is not None:
                    substituted = dict(messages[cursor])
                    substituted["content"] = source_event.call.expected_output
                    messages[cursor] = substituted
            cursor += seg.message_count
    cache[event_id] = messages
    return messages


def _event_to_toolace(
    event_id: str, event: Dict[str, Any], graph: ReplayGraph, _cache: Dict[str, List[Dict[str, Any]]] | None = None
) -> Dict[str, Any]:
    """Convert one graph-event dict to a ToolACE-ShareGPT record.

    Each ``role:assistant`` message with tool calls becomes one ``function_call``
    turn whose value is always a JSON list ``[{"name":…,"arguments":"…"},…]``,
    keeping arguments as a JSON string.  The ``role:tool`` result messages that
    immediately follow are gathered into a single ``observation`` turn as a
    JSON-encoded list ``[{"name":…,"results":…},…]``.
    Plain ``role:assistant`` messages become ``gpt`` turns.
    ``call.expected_output``, when non-empty, is appended as a final ``gpt`` turn.

    When ``expected_output_is_tool_call`` is set, a ``function_call`` turn is
    emitted instead of a ``gpt`` turn. Its arguments are recovered from the
    successor event that actually consumes this event's output via an
    ``output``-type input segment (the successor's materialized assistant
    message IS this event's rendered call — see ``_resolve_output_successor``);
    when no such successor exists, ``expected_output_tool_names`` renders with
    empty ``"{}"`` arguments as a last resort.

    ``output`` and ``async_report`` input segments carry a recorded placeholder
    message (``PLACEHOLDER_PRIOR_ANSWER`` / ``PLACEHOLDER_ASYNC_REPORT``) in
    place of the predecessor's real output, and a ``shared`` segment just
    re-records its source's own (possibly still-unresolved) prefix. Exactly
    like ``_build_messages_with_substitution`` does at replay time -- but
    recursively, since each event's placeholders are only resolvable after its
    own predecessors are -- ``_resolved_messages`` walks the segment chain and
    swaps every placeholder for ``graph.events[source_event_id].call.expected_output``.
    """
    cache: Dict[str, List[Dict[str, Any]]] = _cache if _cache is not None else {}
    call = event["call"]
    messages: List[Dict[str, Any]] = (
        _resolved_messages(event_id, graph, cache) if event_id in graph.events else call["messages"]
    )
    expected_output: str = call.get("expected_output", "") or ""
    tool_defs: List[Dict[str, Any]] = call.get("tool_definitions") or []

    system = ""
    conversations: List[Dict[str, str]] = []
    i = 0

    # Pull the leading system message into the top-level field.
    if messages and messages[0].get("role") == "system":
        system = messages[0].get("content", "")
        i = 1

    while i < len(messages):
        msg = messages[i]
        role = msg.get("role", "")
        # Note LLaMA-Factory's alternation check does not handle final user turns right after a tool result.
        # Fixing this requires changes to the way the synthetic graph is built.
        if role == "user":
            conversations.append({"from": "human", "value": msg.get("content", "")})
            i += 1

        elif role == "assistant":
            tool_calls: List[Dict[str, Any]] = msg.get("tool_calls") or []
            if tool_calls:
                # Always a list, even for a single call.
                fc_value = json.dumps(
                    [
                        {
                            "name": tc.get("function", {}).get("name", ""),
                            "arguments": tc.get("function", {}).get("arguments", "{}"),
                        }
                        for tc in tool_calls
                    ]
                )
                conversations.append({"from": "function_call", "value": fc_value})
                # Collect the immediately-following role:tool messages into one observation.
                # Collect tool results in message order, then try to emit in
                # tool_calls order so function_call[i] aligns with observation[i]
                # even when results arrive out of order (e.g. OTel graphs). Some
                # tool messages carry no tool_call_id at all (e.g. an OTel part
                # with no recorded id) -- those can't be matched by id, so we
                # only attempt id-matching when every tool_call has a distinct,
                # present result id; otherwise we fall back to zipping results
                # to tool_calls positionally by message order.
                tool_results: List[Tuple[str, str]] = []
                j = i + 1
                while j < len(messages) and messages[j].get("role") == "tool":
                    tool_msg = messages[j]
                    tool_results.append((tool_msg.get("tool_call_id", ""), tool_msg.get("content", "")))
                    j += 1
                if tool_results:
                    result_by_id = {tool_call_id: content for tool_call_id, content in tool_results if tool_call_id}
                    call_ids = [tc.get("id", "") for tc in tool_calls]
                    ids_all_matchable = all(cid and cid in result_by_id for cid in call_ids)
                    if ids_all_matchable:
                        results = [
                            {"name": tc.get("function", {}).get("name", ""), "results": result_by_id[tc.get("id", "")]}
                            for tc in tool_calls
                        ]
                    else:
                        results = [{"name": "", "results": content} for _, content in tool_results]
                    conversations.append({"from": "observation", "value": json.dumps(results)})
                i = j
            else:
                conversations.append({"from": "gpt", "value": msg.get("content", "")})
                i += 1

        else:
            # Skip stray tool messages not consumed above (should not occur).
            i += 1

    if expected_output and not call.get("expected_output_is_tool_call"):
        conversations.append({"from": "gpt", "value": expected_output})
    elif call.get("expected_output_is_tool_call"):
        # The recorded call is a tool call; recover its real rendered
        # arguments from the successor event that consumes this event's
        # output via an `output` input segment (see _resolve_output_successor).
        # Fall back to a name-only call with empty arguments only when no
        # such successor exists (e.g. this event is the session terminal).
        tool_names: List[str] = call.get("expected_output_tool_names") or []
        successor = _resolve_output_successor(event_id, graph)
        rendered_calls: List[Dict[str, Any]] | None = None
        if successor is not None:
            successor_event_id, offset = successor
            successor_messages = _resolved_messages(successor_event_id, graph, cache)
            successor_tool_calls = successor_messages[offset].get("tool_calls") or []
            if successor_tool_calls:
                rendered_calls = [
                    {
                        "name": tc.get("function", {}).get("name", ""),
                        "arguments": tc.get("function", {}).get("arguments", "{}"),
                    }
                    for tc in successor_tool_calls
                ]
        if rendered_calls is None:
            rendered_calls = [{"name": n, "arguments": "{}"} for n in tool_names]
        conversations.append({"from": "function_call", "value": json.dumps(rendered_calls)})

    # Preserve graph metadata in a dedicated namespace so standard ShareGPT
    # readers ignore it while inference-perf tooling can recover replay context.
    inference_perf_meta: Dict[str, Any] = {
        "event_id": event_id,
        "predecessor_event_ids": event.get("predecessor_event_ids", []),
        "predecessor_dependency_types": event.get("predecessor_dependency_types", {}),
        "expected_output_tokens": call.get("expected_output_tokens"),
        "input_segments": call.get("input_segments", []),
        "temperature": call.get("temperature"),
        "model": call.get("model", ""),
    }
    if call.get("expected_output_is_tool_call"):
        inference_perf_meta["expected_output_is_tool_call"] = True
    if call.get("expected_output_tool_names") is not None:
        inference_perf_meta["expected_output_tool_names"] = call["expected_output_tool_names"]

    return {
        "system": system,
        "tools": json.dumps(tool_defs),
        "conversations": conversations,
        "metadata": inference_perf_meta,
    }


def graph_to_sharegpt(graph: ReplayGraph) -> List[Dict[str, Any]]:
    """Convert every event in *graph* to a ToolACE-ShareGPT record (one per event)."""
    # One cache shared across all events: resolving descendant N re-resolves
    # its whole predecessor chain, so without sharing this it costs O(events^2).
    cache: Dict[str, List[Dict[str, Any]]] = {}
    return [_event_to_toolace(eid, graph_event_to_dict(event), graph, cache) for eid, event in graph.events.items()]


def main() -> None:
    """Main entry point."""
    ap = argparse.ArgumentParser(
        description="Dump a synthetic agentic workload from a config to a JSON file",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--config", required=True, help="Synthetic agentic config YAML file")
    ap.add_argument("--session-index", type=int, default=0, help="Which session graph to build")
    ap.add_argument(
        "--theme",
        default=None,
        help="Which theme to render (default: first key of cfg.theme_mix)",
    )
    ap.add_argument("--output", required=True, help="Output file path")
    ap.add_argument(
        "--format",
        choices=["replay", "sharegpt"],
        default="replay",
        help=(
            "Output format: 'replay' (default) writes the native inference-perf replay graph JSON; "
            "'sharegpt' writes ToolACE-ShareGPT JSONL (one record per graph event, "
            "compatible with Beryex/ToolACE-sharegpt)"
        ),
    )
    ap.add_argument("--summary", action="store_true", help="Print human-readable graph summary")
    ap.add_argument(
        "--vis_output",
        default=None,
        help="If provided, is the path to the graph structure to be displayed in https://viz-js.com/",
    )
    # Before parse_args(): --help prints the module docstring, which has non-ASCII dashes.
    write_stdout_as_utf8()
    args = ap.parse_args()

    config = read_config(args.config)
    if config.data.type != DataGenType.SyntheticAgentic or config.data.synthetic_agentic is None:
        raise SystemExit("Config must set data.type: synthetic_agentic with a data.synthetic_agentic block")
    cfg = config.data.synthetic_agentic

    theme_name = args.theme if args.theme is not None else next(iter(cfg.theme_mix))
    theme = GENERIC_THEME if theme_name == "generic" else load_theme(theme_name)

    if not (config.tokenizer and config.tokenizer.pretrained_model_name_or_path):
        raise SystemExit(
            "Synthetic graph build needs a tokenizer to size turns. Add a top-level "
            'tokenizer: {pretrained_model_name_or_path: "<model>"} block to your config.'
        )
    tokenizer = CustomTokenizer(config.tokenizer)

    graph = build_graph_for_session(cfg, theme, tokenizer, args.session_index)

    out_path = Path(args.output)
    if args.format == "sharegpt":
        records = graph_to_sharegpt(graph)
        out_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
        print(
            f"Wrote {len(records)} ShareGPT records ({len(graph.events)} events) for session "
            f"{args.session_index}, theme {theme_name} to {args.output}"
        )
    else:
        out_path.write_text(
            json.dumps(graph_to_dict(graph), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(
            f"Wrote synthetic replay graph ({len(graph.events)} events) for session "
            f"{args.session_index}, theme {theme_name} to {args.output}"
        )

    if args.summary:
        print_graph(graph)
    if args.vis_output:
        visualize_graph(graph, args.vis_output)


if __name__ == "__main__":
    main()
