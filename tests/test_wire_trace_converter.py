# Copyright 2025 The Kubernetes Authors.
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

"""Tests for wire capture detection and conversion to OTel traces.

Fixtures are synthetic but mirror the structure of real captures: the wire record
envelope (path/headers/request/response/status/start_unix/total_ms), Chat Completions
JSON and SSE responses, and the Responses API SSE stream whose response.completed
event carries usage and output.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pytest

import inference_perf.datagen.replay.wire_trace_converter as wire_trace_converter
from inference_perf.datagen.replay.otel_trace_replay_datagen import (
    _load_files_to_dataset,
    _normalize_file_trace,
    _rows_for_file,
)
from inference_perf.datagen.replay.otel_trace_to_replay_graph import build_graph, build_raw_calls
from inference_perf.datagen.replay.wire_trace_converter import (
    FORMAT_ANTHROPIC_WIRE,
    FORMAT_CHAT_COMPLETIONS_WIRE,
    FORMAT_OTEL_JSON,
    FORMAT_OTEL_JSONL,
    FORMAT_RESPONSES_WIRE,
    convert_wire_file,
    derive_trace_id,
    detect_trace_format,
    flatten_output_name,
    iter_otel_jsonl_traces,
)

# --------------------------------------------------------------------------------------
# Fixture builders — synthetic payloads shaped like real captures
# --------------------------------------------------------------------------------------

START_UNIX = 1_700_000_000.0


def chat_record(
    *,
    content: Any = "hello",
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    reasoning: Optional[str] = None,
    status: int = 200,
    prompt_tokens: int = 11,
    completion_tokens: int = 5,
    cached_tokens: int = 0,
    session_id: Optional[str] = "sess-chat-1",
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """One Chat Completions wire record. request/response are JSON strings, as on the wire."""
    message: Dict[str, Any] = {"role": "assistant"}
    if reasoning is not None:
        message["reasoning"] = reasoning
        message["reasoning_details"] = [{"index": 0, "type": "reasoning.text", "text": reasoning}]
    message["content"] = content
    if tool_calls is not None:
        message["tool_calls"] = tool_calls

    response: Dict[str, Any] = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": "test/model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls" if tool_calls else "stop",
                "message": message,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }

    request: Dict[str, Any] = {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "you are a test agent"}]},
            {"role": "user", "content": [{"type": "text", "text": "do the thing"}]},
        ],
        "model": "test/model",
    }
    if tools is not None:
        request["tools"] = tools

    headers = {"content-type": "application/json"}
    if session_id:
        headers["x-litellm-session-id"] = session_id

    return {
        "path": "/openai/v1/chat/completions",
        "start_unix": START_UNIX,
        "headers": headers,
        "request": json.dumps(request),
        "model": "test/model",
        "status": status,
        "response": json.dumps(response) if status == 200 else "",
        "total_ms": 250.0,
    }


def streaming_chat_record(
    *,
    content_fragments: Optional[List[str]] = None,
    tool_call_fragments: Optional[List[Dict[str, Any]]] = None,
    prompt_tokens: int = 11,
    completion_tokens: int = 5,
    include_done: bool = True,
) -> Dict[str, Any]:
    """One streaming Chat Completions record with usage in its final chunk."""
    record = chat_record(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    request = json.loads(record["request"])
    request["stream"] = True
    record["request"] = json.dumps(request)

    events: List[Dict[str, Any]] = []
    for content in content_fragments or []:
        events.append(
            {
                "id": "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "model": "test/model",
                "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
                "usage": None,
            }
        )
    for tool_call in tool_call_fragments or []:
        events.append(
            {
                "id": "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "model": "test/model",
                "choices": [{"index": 0, "delta": {"tool_calls": [tool_call]}, "finish_reason": None}],
                "usage": None,
            }
        )
    events.extend(
        [
            {
                "id": "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "model": "test/model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": "tool_calls" if tool_call_fragments else "stop",
                    }
                ],
                "usage": None,
            },
            {
                "id": "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "model": "test/model",
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "prompt_tokens_details": {"cached_tokens": 3},
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            },
        ]
    )
    record["response"] = _sse(events) + ("data: [DONE]\n\n" if include_done else "")
    return record


def _sse(events: List[Dict[str, Any]]) -> str:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events)


def responses_record(
    *,
    status: int = 200,
    input_items: Optional[Union[str, List[Dict[str, Any]]]] = None,
    output_items: Optional[List[Dict[str, Any]]] = None,
    input_tokens: int = 20,
    output_tokens: int = 7,
    reasoning_tokens: int = 0,
    session_id: Optional[str] = "sess-resp-1",
    tools: Optional[List[Dict[str, Any]]] = None,
    previous_response_id: Optional[str] = None,
) -> Dict[str, Any]:
    """One Responses API wire record; the response body is an SSE stream."""
    if input_items is None:
        input_items = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "question"}]}]
    if output_items is None:
        output_items = [{"type": "message", "content": [{"type": "output_text", "text": "answer"}]}]

    completed = {
        "type": "response.completed",
        "response": {
            "id": "resp-test",
            "status": "completed",
            "output": output_items,
            "usage": {
                "input_tokens": input_tokens,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": output_tokens,
                "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
                "total_tokens": input_tokens + output_tokens,
            },
        },
    }
    body = _sse([{"type": "response.created", "response": {"id": "resp-test"}}, completed]) if status == 200 else ""

    request: Dict[str, Any] = {"model": "test/model", "input": input_items, "store": True, "stream": True}
    if tools is not None:
        request["tools"] = tools
    if previous_response_id is not None:
        request["previous_response_id"] = previous_response_id

    headers = {"content-type": "application/json"}
    if session_id:
        headers["session_id"] = session_id

    return {
        "path": "/openai/v1/responses",
        "start_unix": START_UNIX,
        "headers": headers,
        "request": json.dumps(request),
        "model": "test/model",
        "status": status,
        "response": body,
        "total_ms": 500.0,
    }


def anthropic_record(
    *,
    status: int = 200,
    system: Any = None,
    messages: Optional[List[Dict[str, Any]]] = None,
    content_blocks: Optional[List[Dict[str, Any]]] = None,
    tool_arg_fragments: Optional[List[str]] = None,
    stop_reason: str = "end_turn",
    input_tokens: int = 30,
    output_tokens: int = 9,
    cache_read_tokens: int = 0,
    session_id: Optional[str] = "sess-anth-1",
    tools: Optional[List[Dict[str, Any]]] = None,
    path: str = "/anthropic/v1/messages",
) -> Dict[str, Any]:
    """One Anthropic Messages wire record; the response body is an incremental SSE stream.

    Unlike the Responses API stream, nothing restates the finished message, so the events
    are emitted exactly as the real API does: a start, per-block deltas, then a stop.
    """
    if messages is None:
        messages = [{"role": "user", "content": [{"type": "text", "text": "do the thing"}]}]
    if content_blocks is None:
        content_blocks = [{"type": "text", "text": "answer"}]

    events: List[Dict[str, Any]] = [
        {
            "type": "message_start",
            "message": {
                "id": "msg-test",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": "test/model",
                "usage": {"input_tokens": input_tokens, "cache_read_input_tokens": cache_read_tokens},
            },
        }
    ]

    for index, block in enumerate(content_blocks):
        block_type = block.get("type")
        if block_type == "tool_use":
            events.append(
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {
                        "type": "tool_use",
                        "id": block.get("id", ""),
                        "name": block.get("name", ""),
                        "input": {},
                    },
                }
            )
            # Arguments stream as JSON fragments that are only valid once concatenated.
            fragments = tool_arg_fragments if tool_arg_fragments is not None else [json.dumps(block.get("input", {}))]
            for fragment in fragments:
                events.append(
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "input_json_delta", "partial_json": fragment},
                    }
                )
        elif block_type == "thinking":
            events.append(
                {"type": "content_block_start", "index": index, "content_block": {"type": "thinking", "thinking": ""}}
            )
            events.append(
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "thinking_delta", "thinking": block.get("thinking", "")},
                }
            )
        else:
            events.append({"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}})
            events.append(
                {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": block.get("text", "")}}
            )
        events.append({"type": "content_block_stop", "index": index})

    events.append({"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": output_tokens}})
    events.append({"type": "message_stop"})

    request: Dict[str, Any] = {"model": "test/model", "messages": messages, "max_tokens": 1024, "stream": True}
    if system is not None:
        request["system"] = system
    if tools is not None:
        request["tools"] = tools

    headers = {"content-type": "application/json"}
    if session_id:
        headers["session_id"] = session_id

    return {
        "path": path,
        "wire": "anthropic",
        "start_unix": START_UNIX,
        "headers": headers,
        "request": json.dumps(request),
        "model": "test/model",
        "status": status,
        "response": _sse(events) if status == 200 else "",
        "total_ms": 400.0,
    }


def otel_trace(trace_id: str = "trace-1", n_spans: int = 2) -> Dict[str, Any]:
    """A minimal OTel trace document with replayable LLM spans."""
    spans = []
    for i in range(n_spans):
        spans.append(
            {
                "trace_id": trace_id,
                "span_id": f"span{i:04d}",
                "parent_span_id": None,
                "name": "chat test/model",
                "kind": "SPAN_KIND_CLIENT",
                "start_time": f"2024-01-01T00:00:{i:02d}+00:00",
                "end_time": f"2024-01-01T00:00:{i:02d}.500000+00:00",
                "attributes": {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.request.model": "test/model",
                    "gen_ai.usage.input_tokens": 10,
                    "gen_ai.usage.output_tokens": 4,
                    "gen_ai.input.messages": json.dumps(
                        [{"role": "user", "parts": [{"type": "text", "content": f"turn {i}"}]}]
                    ),
                    "gen_ai.output.messages": json.dumps(
                        [{"role": "assistant", "parts": [{"type": "text", "content": f"reply {i}"}]}]
                    ),
                },
                "status": {"code": 1, "message": ""},
            }
        )
    return {"trace_id": trace_id, "span_count": len(spans), "collected_at": "2024-01-01T00:00:00+00:00", "spans": spans}


def write_jsonl(path: Path, records: List[Dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------
# Format detection
# --------------------------------------------------------------------------------------


def test_detect_format_chat_completions_wire(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "calls.jsonl", [chat_record()])
    assert detect_trace_format(f) == FORMAT_CHAT_COMPLETIONS_WIRE


def test_detect_format_responses_wire(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "calls.jsonl", [responses_record()])
    assert detect_trace_format(f) == FORMAT_RESPONSES_WIRE


def test_detect_format_anthropic_wire(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "calls.jsonl", [anthropic_record()])
    assert detect_trace_format(f) == FORMAT_ANTHROPIC_WIRE


def test_detect_format_anthropic_wire_bare_v1_messages_path(tmp_path: Path) -> None:
    """A capture taken directly against the API, with no gateway prefix."""
    f = write_jsonl(tmp_path / "calls.jsonl", [anthropic_record(path="/v1/messages")])
    assert detect_trace_format(f) == FORMAT_ANTHROPIC_WIRE


def test_detect_format_anthropic_wire_from_gateway_root_probe(tmp_path: Path) -> None:
    """Detection reads only line 1, which can be a rejected probe to the gateway root.

    Real captures open with a 405 against "/anthropic" before any /v1/messages call, so
    the wire dialect has to carry detection or the whole file would be rejected.
    """
    probe = anthropic_record(status=405, path="/anthropic")
    f = write_jsonl(tmp_path / "calls.jsonl", [probe, anthropic_record()])
    assert detect_trace_format(f) == FORMAT_ANTHROPIC_WIRE


def test_detect_format_otel_jsonl(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "trace.jsonl", [otel_trace()])
    assert detect_trace_format(f) == FORMAT_OTEL_JSONL


def test_detect_format_otel_json(tmp_path: Path) -> None:
    f = tmp_path / "trace.json"
    f.write_text(json.dumps(otel_trace()), encoding="utf-8")
    assert detect_trace_format(f) == FORMAT_OTEL_JSON


def test_detect_format_pretty_printed_json(tmp_path: Path) -> None:
    """A .json document spans many lines, so detection must parse the whole file."""
    f = tmp_path / "trace.json"
    f.write_text(json.dumps(otel_trace(), indent=2), encoding="utf-8")
    assert detect_trace_format(f) == FORMAT_OTEL_JSON


def test_detect_format_skips_leading_blank_lines(tmp_path: Path) -> None:
    f = tmp_path / "calls.jsonl"
    f.write_text("\n\n  \n" + json.dumps(chat_record()) + "\n", encoding="utf-8")
    assert detect_trace_format(f) == FORMAT_CHAT_COMPLETIONS_WIRE


def test_detect_format_empty_file_raises_naming_file(tmp_path: Path) -> None:
    f = tmp_path / "empty.jsonl"
    f.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match=r"empty\.jsonl.*empty"):
        detect_trace_format(f)


def test_detect_format_top_level_array_raises_naming_file(tmp_path: Path) -> None:
    f = tmp_path / "array.json"
    f.write_text(json.dumps([{"spans": []}]), encoding="utf-8")
    with pytest.raises(ValueError, match=r"array\.json"):
        detect_trace_format(f)


def test_detect_format_unknown_shape_raises_naming_file(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "mystery.jsonl", [{"something": "else"}])
    with pytest.raises(ValueError, match=r"mystery\.jsonl.*unrecognized"):
        detect_trace_format(f)


def test_detect_format_unsupported_api_path_raises(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "embed.jsonl", [{"path": "/openai/v1/embeddings", "request": "{}"}])
    with pytest.raises(ValueError, match=r"embed\.jsonl.*embeddings"):
        detect_trace_format(f)


# --------------------------------------------------------------------------------------
# Chat Completions conversion
# --------------------------------------------------------------------------------------


def test_chat_conversion_basic_span_shape(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "calls.jsonl", [chat_record()])
    trace = convert_wire_file(f)

    assert trace["span_count"] == 1
    span = trace["spans"][0]
    assert span["name"] == "chat test/model"
    assert span["kind"] == "SPAN_KIND_CLIENT"
    assert span["status"] == {"code": 1, "message": ""}
    attrs = span["attributes"]
    assert attrs["gen_ai.operation.name"] == "chat"
    assert attrs["gen_ai.usage.input_tokens"] == 11
    assert attrs["gen_ai.usage.output_tokens"] == 5
    assert attrs["gen_ai.response.finish_reasons"] == ["stop"]
    # start_unix + total_ms drive real timestamps
    assert span["start_time"].startswith("2023-11-14")
    assert span["start_time"] != span["end_time"]


def test_zero_start_unix_is_preserved_and_missing_value_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: List[str] = []
    monkeypatch.setattr(
        wire_trace_converter.logger,
        "warning",
        lambda message, *args: warnings.append(message % args),
    )
    record = chat_record()
    record["start_unix"] = 0
    span = convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["spans"][0]
    assert span["start_time"].startswith("1970-01-01T00:00:00")

    record.pop("start_unix")
    convert_wire_file(write_jsonl(tmp_path / "missing.jsonl", [record]))
    assert any("no start_unix" in warning for warning in warnings)


def test_empty_string_input_messages_are_preserved(tmp_path: Path) -> None:
    chat = chat_record()
    chat_request = json.loads(chat["request"])
    chat_request["messages"] = [{"role": "user", "content": ""}]
    chat["request"] = json.dumps(chat_request)

    anthropic = anthropic_record(messages=[{"role": "user", "content": ""}])

    for index, record in enumerate((chat, anthropic)):
        attrs = convert_wire_file(write_jsonl(tmp_path / f"calls-{index}.jsonl", [record]))["spans"][0]["attributes"]
        assert json.loads(attrs["gen_ai.input.messages"]) == [{"role": "user", "parts": [{"type": "text", "content": ""}]}]


def test_chat_conversion_drops_reasoning(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "calls.jsonl", [chat_record(reasoning="secret chain of thought")])
    trace = convert_wire_file(f)

    blob = json.dumps(trace)
    assert "secret chain of thought" not in blob
    assert "reasoning" not in blob
    parts = json.loads(trace["spans"][0]["attributes"]["gen_ai.output.messages"])[0]["parts"]
    assert [p["type"] for p in parts] == ["text"]


def test_chat_conversion_tool_calls_arguments_parsed_to_dict(tmp_path: Path) -> None:
    tool_calls = [
        {
            "index": 0,
            "type": "function",
            "id": "call-1",
            "function": {"name": "list_files", "arguments": '{"directory": "/tmp"}'},
        }
    ]
    f = write_jsonl(tmp_path / "calls.jsonl", [chat_record(content=None, tool_calls=tool_calls)])
    trace = convert_wire_file(f)

    parts = json.loads(trace["spans"][0]["attributes"]["gen_ai.output.messages"])[0]["parts"]
    assert len(parts) == 1
    assert parts[0]["type"] == "tool_call"
    assert parts[0]["id"] == "call-1"
    assert parts[0]["name"] == "list_files"
    # arguments arrive as a JSON string on the wire and must become a dict
    assert parts[0]["arguments"] == {"directory": "/tmp"}


def test_chat_conversion_malformed_arguments_preserved_raw(tmp_path: Path) -> None:
    tool_calls = [{"type": "function", "id": "call-1", "function": {"name": "f", "arguments": "not json"}}]
    f = write_jsonl(tmp_path / "calls.jsonl", [chat_record(content=None, tool_calls=tool_calls)])
    trace = convert_wire_file(f)

    parts = json.loads(trace["spans"][0]["attributes"]["gen_ai.output.messages"])[0]["parts"]
    assert parts[0]["arguments"] == {"_raw": "not json"}


def test_chat_conversion_keeps_content_part_boundaries(tmp_path: Path) -> None:
    """Structured content keeps one OTel part per source part, not a joined string."""
    content = [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}]
    f = write_jsonl(tmp_path / "calls.jsonl", [chat_record(content=content)])
    trace = convert_wire_file(f)

    parts = json.loads(trace["spans"][0]["attributes"]["gen_ai.output.messages"])[0]["parts"]
    assert [p["content"] for p in parts] == ["first", "second"]


def test_chat_conversion_tool_result_becomes_user_message(tmp_path: Path) -> None:
    record = chat_record()
    request = json.loads(record["request"])
    request["messages"].append({"role": "tool", "tool_call_id": "call-1", "content": "the result", "name": "f"})
    record["request"] = json.dumps(request)
    f = write_jsonl(tmp_path / "calls.jsonl", [record])

    messages = json.loads(convert_wire_file(f)["spans"][0]["attributes"]["gen_ai.input.messages"])
    tool_msg = messages[-1]
    # tool results are carried on a user message per the OTel parts convention
    assert tool_msg["role"] == "user"
    assert tool_msg["parts"][0] == {"type": "tool_call_response", "id": "call-1", "result": "the result"}


def test_chat_conversion_tool_definitions_unwrapped(tmp_path: Path) -> None:
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]
    f = write_jsonl(tmp_path / "calls.jsonl", [chat_record(tools=tools)])
    trace = convert_wire_file(f)

    defs = json.loads(trace["spans"][0]["attributes"]["gen_ai.tool.definitions"])
    assert defs == [{"type": "function", "name": "f", "description": "d", "parameters": {"type": "object"}}]


def test_chat_conversion_cached_tokens_recorded(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "calls.jsonl", [chat_record(cached_tokens=7)])
    attrs = convert_wire_file(f)["spans"][0]["attributes"]
    assert attrs["gen_ai.usage.cache_read_tokens"] == 7


def test_chat_conversion_reassembles_streamed_text_and_usage(tmp_path: Path) -> None:
    record = streaming_chat_record(content_fragments=["hello", " world"], prompt_tokens=21, completion_tokens=7)
    attrs = convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["spans"][0]["attributes"]

    assert attrs["gen_ai.usage.input_tokens"] == 21
    assert attrs["gen_ai.usage.output_tokens"] == 7
    assert attrs["gen_ai.usage.cache_read_tokens"] == 3
    assert attrs["gen_ai.response.id"] == "chatcmpl-stream"
    assert attrs["gen_ai.response.finish_reasons"] == ["stop"]
    assert json.loads(attrs["gen_ai.output.messages"]) == [
        {"role": "assistant", "parts": [{"type": "text", "content": "hello world"}], "finish_reason": "stop"}
    ]


def test_chat_conversion_reassembles_streamed_tool_call(tmp_path: Path) -> None:
    fragments = [
        {
            "index": 0,
            "type": "function",
            "id": "call-1",
            "function": {"name": "list_files", "arguments": '{"dire'},
        },
        {"index": 0, "function": {"name": None, "arguments": 'ctory":"/tmp"}'}},
    ]
    record = streaming_chat_record(tool_call_fragments=fragments)
    attrs = convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["spans"][0]["attributes"]

    parts = json.loads(attrs["gen_ai.output.messages"])[0]["parts"]
    assert parts == [{"type": "tool_call", "id": "call-1", "name": "list_files", "arguments": {"directory": "/tmp"}}]
    assert attrs["gen_ai.response.finish_reasons"] == ["tool_calls"]


def test_chat_conversion_allows_repeated_tool_metadata(tmp_path: Path) -> None:
    fragments = [
        {
            "index": 0,
            "id": "call-1",
            "function": {"name": "list_files", "arguments": '{"dire'},
        },
        {
            "index": 0,
            "id": "call-1",
            "function": {"name": "list_files", "arguments": 'ctory":"/tmp"}'},
        },
    ]
    record = streaming_chat_record(tool_call_fragments=fragments)

    attrs = convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["spans"][0]["attributes"]

    assert json.loads(attrs["gen_ai.output.messages"])[0]["parts"] == [
        {"type": "tool_call", "id": "call-1", "name": "list_files", "arguments": {"directory": "/tmp"}}
    ]


@pytest.mark.parametrize(
    "second_fragment",
    [
        {"index": 0, "id": "call-2", "function": {"arguments": "1}"}},
        {"index": 0, "function": {"name": "other", "arguments": "1}"}},
    ],
    ids=["conflicting-id", "conflicting-name"],
)
def test_chat_conversion_rejects_conflicting_tool_metadata(tmp_path: Path, second_fragment: Dict[str, Any]) -> None:
    first_fragment = {
        "index": 0,
        "id": "call-1",
        "function": {"name": "run", "arguments": '{"value":'},
    }
    record = streaming_chat_record(tool_call_fragments=[first_fragment, second_fragment])

    assert convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["span_count"] == 0


def test_chat_conversion_skips_incomplete_stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: List[str] = []
    monkeypatch.setattr(
        wire_trace_converter.logger,
        "warning",
        lambda message, *args: warnings.append(message % args),
    )
    record = streaming_chat_record(content_fragments=["partial"], include_done=False)

    trace = convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))

    assert trace["span_count"] == 0
    assert "Skipping incomplete or invalid Chat Completions SSE wire record at line 1" in warnings


@pytest.mark.parametrize(
    "bad_event",
    ["{not json}", json.dumps({"error": {"message": "generation failed"}})],
    ids=["malformed-json", "error-event"],
)
def test_chat_conversion_rejects_invalid_event_before_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_event: str
) -> None:
    warnings: List[str] = []
    monkeypatch.setattr(
        wire_trace_converter.logger,
        "warning",
        lambda message, *args: warnings.append(message % args),
    )
    record = streaming_chat_record(content_fragments=["partial"])
    record["response"] = record["response"].replace("data: [DONE]", f"data: {bad_event}\n\ndata: [DONE]")

    trace = convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))

    assert trace["span_count"] == 0
    assert "Skipping incomplete or invalid Chat Completions SSE wire record at line 1" in warnings


def test_chat_conversion_rejects_done_without_finish_reason(tmp_path: Path) -> None:
    record = streaming_chat_record(content_fragments=["partial"])
    lines = [line for line in record["response"].splitlines() if line]
    events = [json.loads(line[6:]) for line in lines if line != "data: [DONE]"]
    events = [event for event in events if not any(choice.get("finish_reason") for choice in event.get("choices", []))]
    record["response"] = _sse(events) + "data: [DONE]\n\n"

    assert convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["span_count"] == 0


def test_chat_conversion_rejects_finish_event_after_done(tmp_path: Path) -> None:
    record = streaming_chat_record(content_fragments=["partial"])
    lines = [line for line in record["response"].splitlines() if line]
    events = [json.loads(line[6:]) for line in lines if line != "data: [DONE]"]
    finish_event = next(event for event in events if any(c.get("finish_reason") for c in event.get("choices", [])))
    events.remove(finish_event)
    record["response"] = _sse(events) + "data: [DONE]\n\n" + _sse([finish_event])

    assert convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["span_count"] == 0


def test_chat_conversion_accepts_trimmed_final_event(tmp_path: Path) -> None:
    record = streaming_chat_record(content_fragments=["complete"])
    record["response"] = record["response"].rstrip("\n")

    attrs = convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["spans"][0]["attributes"]
    assert json.loads(attrs["gen_ai.output.messages"])[0]["parts"] == [{"type": "text", "content": "complete"}]


def test_chat_conversion_omits_usage_attributes_when_stream_has_no_usage(tmp_path: Path) -> None:
    record = streaming_chat_record(content_fragments=["complete"])
    events = record["response"].split("\n\n")
    record["response"] = "\n\n".join(event for event in events if '"choices": []' not in event)

    attrs = convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["spans"][0]["attributes"]

    assert "gen_ai.usage.input_tokens" not in attrs
    assert "gen_ai.usage.output_tokens" not in attrs


@pytest.mark.parametrize(
    "bad_tool_call",
    [
        {"index": "0", "id": "call-1", "function": {"name": "run", "arguments": "{}"}},
        {"index": True, "id": "call-1", "function": {"name": "run", "arguments": "{}"}},
        {"index": 0, "function": {"name": "run", "arguments": "{}"}},
    ],
    ids=["string-index", "boolean-index", "missing-id"],
)
def test_chat_conversion_rejects_invalid_finished_tool_call(tmp_path: Path, bad_tool_call: Dict[str, Any]) -> None:
    record = streaming_chat_record(tool_call_fragments=[bad_tool_call])

    assert convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["span_count"] == 0


def test_chat_conversion_rejects_sse_based_on_response_not_request_flag(tmp_path: Path) -> None:
    record = streaming_chat_record(content_fragments=["partial"], include_done=False)
    request = json.loads(record["request"])
    request["stream"] = False
    record["request"] = json.dumps(request)

    assert convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["span_count"] == 0


@pytest.mark.parametrize("response", ["", "event: chat.completion.chunk\n"])
def test_chat_conversion_rejects_streaming_request_with_response_truncated_before_data(tmp_path: Path, response: str) -> None:
    record = streaming_chat_record(content_fragments=["partial"])
    record["response"] = response

    assert convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["span_count"] == 0


def test_chat_conversion_rejects_boolean_choice_index(tmp_path: Path) -> None:
    record = streaming_chat_record(content_fragments=["partial"])
    record["response"] = record["response"].replace('"index": 0', '"index": true', 1)

    assert convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["span_count"] == 0


def test_chat_conversion_rejects_multiple_choices(tmp_path: Path) -> None:
    record = streaming_chat_record(content_fragments=["first"])
    extra_choice = {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "model": "test/model",
        "choices": [{"index": 1, "delta": {"content": "second"}, "finish_reason": "stop"}],
        "usage": None,
    }
    record["response"] = record["response"].replace("data: [DONE]", _sse([extra_choice]) + "data: [DONE]")

    assert convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["span_count"] == 0


@pytest.mark.parametrize(
    "bad_delta",
    [
        {"choices": 1},
        {"choices": [{"index": 0, "delta": {"tool_calls": 1}}]},
    ],
    ids=["choices-not-list", "tool-calls-not-list"],
)
def test_chat_conversion_rejects_malformed_chunk_shapes(tmp_path: Path, bad_delta: Dict[str, Any]) -> None:
    record = streaming_chat_record(content_fragments=["partial"])
    malformed = {"id": "chatcmpl-stream", "object": "chat.completion.chunk", **bad_delta}
    record["response"] = record["response"].replace("data: [DONE]", _sse([malformed]) + "data: [DONE]")

    assert convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["span_count"] == 0


def test_chat_conversion_rejects_meaningful_delta_after_finish(tmp_path: Path) -> None:
    record = streaming_chat_record(content_fragments=["complete"])
    late_delta = {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": " too late"}, "finish_reason": None}],
    }
    record["response"] = record["response"].replace("data: [DONE]", _sse([late_delta]) + "data: [DONE]")

    assert convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["span_count"] == 0


def test_chat_conversion_parses_multiline_sse_data_event(tmp_path: Path) -> None:
    record = streaming_chat_record(content_fragments=["hello"])
    first_event, remainder = record["response"].split("\n\n", 1)
    first_event = first_event.replace(', "choices"', ',\ndata: "choices"', 1)
    record["response"] = first_event + "\n\n" + remainder

    attrs = convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["spans"][0]["attributes"]

    assert json.loads(attrs["gen_ai.output.messages"])[0]["parts"] == [{"type": "text", "content": "hello"}]


def test_chat_conversion_reassembles_interleaved_tool_calls(tmp_path: Path) -> None:
    fragments = [
        {"index": 0, "id": "call-0", "function": {"name": "first", "arguments": '{"a":'}},
        {"index": 1, "id": "call-1", "function": {"name": "second", "arguments": '{"b":'}},
        {"index": 0, "function": {"arguments": "1}"}},
        {"index": 1, "function": {"arguments": "2}"}},
    ]
    record = streaming_chat_record(tool_call_fragments=fragments)

    attrs = convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["spans"][0]["attributes"]

    assert json.loads(attrs["gen_ai.output.messages"])[0]["parts"] == [
        {"type": "tool_call", "id": "call-0", "name": "first", "arguments": {"a": 1}},
        {"type": "tool_call", "id": "call-1", "name": "second", "arguments": {"b": 2}},
    ]


# --------------------------------------------------------------------------------------
# Responses API conversion
# --------------------------------------------------------------------------------------


def test_responses_conversion_parses_sse_completed(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "calls.jsonl", [responses_record()])
    span = convert_wire_file(f)["spans"][0]

    attrs = span["attributes"]
    assert attrs["gen_ai.usage.input_tokens"] == 20
    assert attrs["gen_ai.usage.output_tokens"] == 7
    assert attrs["gen_ai.response.id"] == "resp-test"
    assert attrs["gen_ai.response.finish_reasons"] == ["stop"]
    parts = json.loads(attrs["gen_ai.output.messages"])[0]["parts"]
    assert parts == [{"type": "text", "content": "answer"}]


@pytest.mark.parametrize("separator", ["\n", "\n\n"])
def test_responses_conversion_accepts_legacy_and_trimmed_sse_framing(tmp_path: Path, separator: str) -> None:
    record = responses_record()
    if separator == "\n":
        record["response"] = record["response"].replace("\n\n", "\n")
    else:
        record["response"] = record["response"].rstrip("\n")

    attrs = convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["spans"][0]["attributes"]

    assert attrs["gen_ai.response.id"] == "resp-test"
    assert attrs["gen_ai.usage.output_tokens"] == 7


def test_responses_conversion_non_streaming_string_input_and_instructions(tmp_path: Path) -> None:
    record = responses_record(input_items="question")
    request = json.loads(record["request"])
    request.update({"stream": False, "instructions": "be concise"})
    record["request"] = json.dumps(request)
    record["response"] = json.dumps(
        {
            "id": "resp-json",
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "answer"}]}],
            "usage": {"input_tokens": 12, "output_tokens": 3},
        }
    )

    attrs = convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["spans"][0]["attributes"]

    assert attrs["gen_ai.usage.input_tokens"] == 12
    assert attrs["gen_ai.usage.output_tokens"] == 3
    assert attrs["gen_ai.response.id"] == "resp-json"
    assert json.loads(attrs["gen_ai.input.messages"]) == [
        {"role": "system", "parts": [{"type": "text", "content": "be concise"}]},
        {"role": "user", "parts": [{"type": "text", "content": "question"}]},
    ]
    assert json.loads(attrs["gen_ai.output.messages"])[0]["parts"] == [{"type": "text", "content": "answer"}]


@pytest.mark.parametrize("instructions", ["", "   ", ["not", "a", "string"], {"text": "not a string"}])
def test_responses_invalid_or_blank_instructions_are_ignored(tmp_path: Path, instructions: Any) -> None:
    record = responses_record()
    request = json.loads(record["request"])
    request["instructions"] = instructions
    record["request"] = json.dumps(request)

    messages = json.loads(
        convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["spans"][0]["attributes"]["gen_ai.input.messages"]
    )
    assert [message["role"] for message in messages] == ["user"]


def test_responses_previous_response_id_is_skipped_with_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: List[str] = []
    monkeypatch.setattr(
        wire_trace_converter.logger,
        "warning",
        lambda message, *args: warnings.append(message % args),
    )
    trace = convert_wire_file(
        write_jsonl(
            tmp_path / "calls.jsonl",
            [
                responses_record(),
                responses_record(previous_response_id=""),
                responses_record(previous_response_id="resp-prior"),
            ],
        )
    )

    assert trace["span_count"] == 2
    assert warnings == [
        "Skipping Responses API wire record at line 3: previous_response_id is not supported because wire replay "
        "cannot reconstruct the referenced conversation context"
    ]


def test_responses_conversion_input_item_types(tmp_path: Path) -> None:
    input_items: List[Dict[str, Any]] = [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "ask"}]},
        {"type": "reasoning", "summary": [], "encrypted_content": "OPAQUE"},
        {"type": "function_call", "name": "run", "arguments": '{"cmd": "ls"}', "call_id": "c1"},
        {"type": "function_call_output", "call_id": "c1", "output": "file.txt"},
    ]
    f = write_jsonl(tmp_path / "calls.jsonl", [responses_record(input_items=input_items)])
    trace = convert_wire_file(f)

    messages = json.loads(trace["spans"][0]["attributes"]["gen_ai.input.messages"])
    assert [m["parts"][0]["type"] for m in messages] == ["text", "tool_call", "tool_call_response"]
    assert messages[1]["parts"][0]["arguments"] == {"cmd": "ls"}
    assert messages[2]["role"] == "user"
    # the encrypted reasoning item is skipped entirely
    assert "OPAQUE" not in json.dumps(trace)


def test_responses_conversion_drops_reasoning_output(tmp_path: Path) -> None:
    output_items = [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking hard"}], "encrypted_content": "X"},
        {"type": "message", "content": [{"type": "output_text", "text": "final"}]},
    ]
    f = write_jsonl(tmp_path / "calls.jsonl", [responses_record(output_items=output_items, reasoning_tokens=42)])
    trace = convert_wire_file(f)

    blob = json.dumps(trace)
    assert "thinking hard" not in blob
    assert "reasoning" not in blob
    parts = json.loads(trace["spans"][0]["attributes"]["gen_ai.output.messages"])[0]["parts"]
    assert parts == [{"type": "text", "content": "final"}]


def test_responses_conversion_flat_tool_definitions(tmp_path: Path) -> None:
    tools = [{"type": "function", "name": "exec", "description": "run", "parameters": {"type": "object"}}]
    f = write_jsonl(tmp_path / "calls.jsonl", [responses_record(tools=tools)])
    defs = json.loads(convert_wire_file(f)["spans"][0]["attributes"]["gen_ai.tool.definitions"])
    assert defs == [{"type": "function", "name": "exec", "description": "run", "parameters": {"type": "object"}}]


# --------------------------------------------------------------------------------------
# Anthropic Messages conversion
# --------------------------------------------------------------------------------------


def test_anthropic_conversion_basic_span_shape(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "calls.jsonl", [anthropic_record()])
    trace = convert_wire_file(f)

    assert trace["span_count"] == 1
    span = trace["spans"][0]
    assert span["name"] == "chat test/model"
    assert span["kind"] == "SPAN_KIND_CLIENT"
    assert span["status"] == {"code": 1, "message": ""}
    attrs = span["attributes"]
    assert attrs["gen_ai.operation.name"] == "chat"
    assert attrs["gen_ai.usage.input_tokens"] == 30
    assert attrs["gen_ai.usage.output_tokens"] == 9
    # end_turn is normalized to the finish_reason vocabulary the OpenAI converters emit.
    assert attrs["gen_ai.response.finish_reasons"] == ["stop"]
    assert span["start_time"].startswith("2023-11-14")
    assert span["start_time"] != span["end_time"]


def test_anthropic_conversion_reassembles_streamed_text(tmp_path: Path) -> None:
    """Nothing in the stream restates the message, so text_delta events must accumulate."""
    f = write_jsonl(tmp_path / "calls.jsonl", [anthropic_record(content_blocks=[{"type": "text", "text": "hello world"}])])
    parts = json.loads(convert_wire_file(f)["spans"][0]["attributes"]["gen_ai.output.messages"])[0]["parts"]
    assert parts == [{"type": "text", "content": "hello world"}]


def test_anthropic_conversion_non_streaming_with_cache_creation_tokens(tmp_path: Path) -> None:
    record = anthropic_record()
    request = json.loads(record["request"])
    request["stream"] = False
    record["request"] = json.dumps(request)
    record["response"] = json.dumps(
        {
            "id": "msg-json",
            "content": [{"type": "text", "text": "answer"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 30,
                "cache_read_input_tokens": 20,
                "cache_creation_input_tokens": 40,
                "output_tokens": 9,
            },
        }
    )

    attrs = convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["spans"][0]["attributes"]

    assert attrs["gen_ai.usage.input_tokens"] == 90
    assert attrs["gen_ai.usage.output_tokens"] == 9
    assert attrs["gen_ai.usage.cache_read_tokens"] == 20
    assert attrs["gen_ai.response.id"] == "msg-json"
    assert json.loads(attrs["gen_ai.output.messages"])[0]["parts"] == [{"type": "text", "content": "answer"}]


def test_anthropic_count_tokens_record_is_skipped(tmp_path: Path) -> None:
    count = anthropic_record(path="/anthropic/v1/messages/count_tokens?beta=true")
    f = write_jsonl(tmp_path / "calls.jsonl", [count, anthropic_record()])
    assert convert_wire_file(f)["span_count"] == 1


def test_anthropic_conversion_tool_use_arguments_reassembled_from_fragments(tmp_path: Path) -> None:
    """input_json_delta streams arguments as fragments that are invalid until joined."""
    block = {"type": "tool_use", "id": "toolu_1", "name": "Bash"}
    record = anthropic_record(
        content_blocks=[block],
        tool_arg_fragments=['{"comm', 'and": "ls', ' -la"}'],
        stop_reason="tool_use",
    )
    f = write_jsonl(tmp_path / "calls.jsonl", [record])
    attrs = convert_wire_file(f)["spans"][0]["attributes"]

    parts = json.loads(attrs["gen_ai.output.messages"])[0]["parts"]
    assert parts == [{"type": "tool_call", "id": "toolu_1", "name": "Bash", "arguments": {"command": "ls -la"}}]
    assert attrs["gen_ai.response.finish_reasons"] == ["tool_calls"]


def test_anthropic_conversion_drops_thinking_blocks(tmp_path: Path) -> None:
    """thinking is skipped like OpenAI reasoning; see the note in docs/superpowers/notes."""
    record = anthropic_record(
        content_blocks=[{"type": "thinking", "thinking": "secret deliberation"}, {"type": "text", "text": "final"}],
        messages=[
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "prior deliberation", "signature": "sig"},
                    {"type": "text", "text": "kept"},
                ],
            }
        ],
    )
    f = write_jsonl(tmp_path / "calls.jsonl", [record])
    trace = convert_wire_file(f)

    blob = json.dumps(trace)
    assert "secret deliberation" not in blob
    assert "prior deliberation" not in blob
    out_parts = json.loads(trace["spans"][0]["attributes"]["gen_ai.output.messages"])[0]["parts"]
    assert out_parts == [{"type": "text", "content": "final"}]
    in_parts = json.loads(trace["spans"][0]["attributes"]["gen_ai.input.messages"])[0]["parts"]
    assert in_parts == [{"type": "text", "content": "kept"}]


def test_anthropic_conversion_tool_result_becomes_user_message(tmp_path: Path) -> None:
    """A tool_result rides on a user message, as role=tool does in Chat Completions."""
    messages = [
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_9", "content": "exit 0"}]},
    ]
    f = write_jsonl(tmp_path / "calls.jsonl", [anthropic_record(messages=messages)])
    msgs = json.loads(convert_wire_file(f)["spans"][0]["attributes"]["gen_ai.input.messages"])

    assert msgs == [
        {"role": "user", "parts": [{"type": "tool_call_response", "id": "toolu_9", "result": "exit 0"}]},
    ]


def test_anthropic_conversion_structured_tool_result_serialized(tmp_path: Path) -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_9", "content": [{"type": "text", "text": "ok"}]},
            ],
        },
    ]
    f = write_jsonl(tmp_path / "calls.jsonl", [anthropic_record(messages=messages)])
    part = json.loads(convert_wire_file(f)["spans"][0]["attributes"]["gen_ai.input.messages"])[0]["parts"][0]
    assert part["type"] == "tool_call_response"
    assert json.loads(part["result"]) == [{"type": "text", "text": "ok"}]


def test_anthropic_conversion_system_list_becomes_system_message(tmp_path: Path) -> None:
    """system is a top-level field, not a message, and is commonly a list of text blocks."""
    system = [{"type": "text", "text": "you are a test agent"}]
    f = write_jsonl(tmp_path / "calls.jsonl", [anthropic_record(system=system)])
    msgs = json.loads(convert_wire_file(f)["spans"][0]["attributes"]["gen_ai.input.messages"])

    assert msgs[0] == {"role": "system", "parts": [{"type": "text", "content": "you are a test agent"}]}
    assert msgs[1]["role"] == "user"


def test_anthropic_conversion_system_string_becomes_system_message(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "calls.jsonl", [anthropic_record(system="be brief")])
    msgs = json.loads(convert_wire_file(f)["spans"][0]["attributes"]["gen_ai.input.messages"])
    assert msgs[0] == {"role": "system", "parts": [{"type": "text", "content": "be brief"}]}


def test_anthropic_conversion_absent_system_emits_no_system_message(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "calls.jsonl", [anthropic_record()])
    msgs = json.loads(convert_wire_file(f)["spans"][0]["attributes"]["gen_ai.input.messages"])
    assert [m["role"] for m in msgs] == ["user"]


def test_anthropic_conversion_tool_definitions_from_input_schema(tmp_path: Path) -> None:
    """Anthropic names the schema input_schema where OpenAI uses parameters."""
    tools = [{"name": "exec", "description": "run", "input_schema": {"type": "object", "properties": {}}}]
    f = write_jsonl(tmp_path / "calls.jsonl", [anthropic_record(tools=tools)])
    defs = json.loads(convert_wire_file(f)["spans"][0]["attributes"]["gen_ai.tool.definitions"])
    assert defs == [
        {"type": "function", "name": "exec", "description": "run", "parameters": {"type": "object", "properties": {}}}
    ]


def test_anthropic_conversion_cache_read_tokens_added_back_to_input(tmp_path: Path) -> None:
    """Anthropic reports input_tokens net of cache hits; the span reports the full prompt."""
    f = write_jsonl(tmp_path / "calls.jsonl", [anthropic_record(input_tokens=100, cache_read_tokens=900)])
    attrs = convert_wire_file(f)["spans"][0]["attributes"]
    assert attrs["gen_ai.usage.input_tokens"] == 1000
    assert attrs["gen_ai.usage.cache_read_tokens"] == 900


def test_anthropic_conversion_max_tokens_stop_reason_mapped(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "calls.jsonl", [anthropic_record(stop_reason="max_tokens")])
    attrs = convert_wire_file(f)["spans"][0]["attributes"]
    assert attrs["gen_ai.response.finish_reasons"] == ["length"]


def test_anthropic_conversion_blocks_keep_source_order(tmp_path: Path) -> None:
    """Block indices address a dict, so ordering must come from the index, not arrival."""
    blocks: List[Dict[str, Any]] = [
        {"type": "text", "text": "first"},
        {"type": "tool_use", "id": "toolu_2", "name": "Read", "input": {"file": "a.py"}},
    ]
    f = write_jsonl(tmp_path / "calls.jsonl", [anthropic_record(content_blocks=blocks, stop_reason="tool_use")])
    parts = json.loads(convert_wire_file(f)["spans"][0]["attributes"]["gen_ai.output.messages"])[0]["parts"]
    assert [p["type"] for p in parts] == ["text", "tool_call"]
    assert parts[1]["arguments"] == {"file": "a.py"}


def test_anthropic_conversion_truncated_stream_is_skipped(tmp_path: Path) -> None:
    record = anthropic_record()
    record["response"] = ""
    f = write_jsonl(tmp_path / "calls.jsonl", [record])
    assert convert_wire_file(f)["span_count"] == 0


@pytest.mark.parametrize("api", ["responses", "anthropic"])
def test_successful_http_sse_error_is_skipped(tmp_path: Path, api: str) -> None:
    record = responses_record() if api == "responses" else anthropic_record()
    events: List[Dict[str, Any]] = []
    if api == "anthropic":
        events.extend(
            [
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg-partial",
                        "content": [],
                        "usage": {"input_tokens": 160_242},
                    },
                },
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "partial output"},
                },
            ]
        )
    events.append({"type": "error", "error": {"type": "api_error", "message": "provider_connection_failed"}})
    record["response"] = _sse(events)
    assert convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))["span_count"] == 0


@pytest.mark.parametrize("api", ["responses", "anthropic"])
def test_non_2xx_stream_remains_an_error_span(tmp_path: Path, api: str) -> None:
    record = responses_record(status=502) if api == "responses" else anthropic_record(status=502)
    trace = convert_wire_file(write_jsonl(tmp_path / "calls.jsonl", [record]))

    assert trace["span_count"] == 1
    assert trace["spans"][0]["status"]["code"] == 2


# --------------------------------------------------------------------------------------
# Error spans
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("status", [500, 502, 404, 429])
def test_http_error_marks_span_as_error(tmp_path: Path, status: int) -> None:
    f = write_jsonl(tmp_path / "calls.jsonl", [chat_record(status=status)])
    span = convert_wire_file(f)["spans"][0]
    assert span["status"] == {"code": 2, "message": f"HTTP {status}"}
    assert span["attributes"]["http.response.status_code"] == status


def test_error_spans_excluded_from_replay_calls(tmp_path: Path) -> None:
    # Distinct content per record: identical spans are deduplicated by the graph builder.
    records = [
        chat_record(content="first"),
        chat_record(content="second", status=502),
        chat_record(content="third"),
    ]
    f = write_jsonl(tmp_path / "calls.jsonl", records)
    spans = convert_wire_file(f)["spans"]
    assert len(spans) == 3

    calls, _ = build_raw_calls(spans, include_errors=False)
    assert len(calls) == 2
    calls_with_errors, _ = build_raw_calls(spans, include_errors=True)
    assert len(calls_with_errors) == 3


# --------------------------------------------------------------------------------------
# trace_id derivation
# --------------------------------------------------------------------------------------


def test_trace_id_from_session_header(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "calls.jsonl", [chat_record(session_id="abc-def-123")])
    assert derive_trace_id(f) == "abcdef123"


def test_trace_id_unique_per_path_when_no_header(tmp_path: Path) -> None:
    """Capture trees reuse one leaf name, so the fallback must not collide."""
    ids = set()
    for i in range(3):
        d = tmp_path / f"session{i}" / "model"
        d.mkdir(parents=True)
        ids.add(derive_trace_id(write_jsonl(d / "calls.jsonl", [chat_record(session_id=None)])))
    assert len(ids) == 3


def test_trace_id_is_stable_across_calls(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "calls.jsonl", [chat_record(session_id=None)])
    assert derive_trace_id(f) == derive_trace_id(f)


# --------------------------------------------------------------------------------------
# Streaming and multi-trace files
# --------------------------------------------------------------------------------------


def test_iter_otel_jsonl_yields_each_trace(tmp_path: Path) -> None:
    f = write_jsonl(tmp_path / "traces.jsonl", [otel_trace("t1"), otel_trace("t2"), otel_trace("t3")])
    assert [d["trace_id"] for d in iter_otel_jsonl_traces(f)] == ["t1", "t2", "t3"]


def test_otel_jsonl_multi_row_session_ids_unique(tmp_path: Path) -> None:
    """Rows lacking trace_id must not collapse onto one filename-derived session_id."""
    docs = []
    for _ in range(3):
        doc = otel_trace()
        doc.pop("trace_id")
        docs.append(doc)
    f = write_jsonl(tmp_path / "traces.jsonl", docs)

    rows = _rows_for_file(f, skip_invalid=False)
    assert len(rows) == 3
    assert len({r["session_id"] for r in rows}) == 3


def test_otel_jsonl_single_row_keeps_plain_session_id(tmp_path: Path) -> None:
    """A single-trace file keeps the unsuffixed id, so existing behavior is unchanged."""
    doc = otel_trace()
    doc.pop("trace_id")
    f = write_jsonl(tmp_path / "solo.jsonl", [doc])
    assert _rows_for_file(f, skip_invalid=False)[0]["session_id"] == "solo"


def test_wire_file_with_no_convertible_records_raises(tmp_path: Path) -> None:
    record = chat_record()
    record["request"] = "{not valid json"
    f = write_jsonl(tmp_path / "calls.jsonl", [record])
    with pytest.raises(ValueError, match="no convertible spans"):
        _rows_for_file(f, skip_invalid=False)


# --------------------------------------------------------------------------------------
# Loader integration
# --------------------------------------------------------------------------------------


def test_load_directory_mixed_json_and_jsonl(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text(json.dumps(otel_trace("otel-doc")), encoding="utf-8")
    write_jsonl(tmp_path / "b.jsonl", [otel_trace("otel-line")])
    write_jsonl(tmp_path / "c.jsonl", [chat_record(session_id="chat-sess")])
    write_jsonl(tmp_path / "d.jsonl", [responses_record(session_id="resp-sess")])

    files = sorted(p for p in tmp_path.glob("*.json*"))
    dataset = _load_files_to_dataset(files, skip_invalid=False)

    assert len(dataset) == 4
    assert len(set(dataset["session_id"])) == 4
    for i in range(len(dataset)):
        assert dataset[i]["spans"], "every row should carry spans"


def test_skip_invalid_files_honored_for_shape_errors(tmp_path: Path) -> None:
    (tmp_path / "good.json").write_text(json.dumps(otel_trace()), encoding="utf-8")
    (tmp_path / "bad.jsonl").write_text("{not json at all", encoding="utf-8")
    files = sorted(p for p in tmp_path.glob("*.json*"))

    assert len(_load_files_to_dataset(files, skip_invalid=True)) == 1
    with pytest.raises(ValueError, match=r"bad\.jsonl"):
        _load_files_to_dataset(files, skip_invalid=False)


def test_json_path_behavior_unchanged(tmp_path: Path) -> None:
    """The pre-existing .json path must keep its exact row shape."""
    doc = otel_trace("keep-me")
    f = tmp_path / "trace.json"
    f.write_text(json.dumps(doc), encoding="utf-8")

    row = _rows_for_file(f, skip_invalid=False)[0]
    expected = _normalize_file_trace(doc, f.name, str(f))
    assert row == expected
    assert row["session_id"] == "keep-me"
    assert row["source_id"] == str(f)
    assert row["harness"] == "unknown"
    assert row["benchmark"] == "unknown"


def test_normalize_rejects_top_level_array(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected an OTel trace object"):
        _normalize_file_trace([], "arr.json", str(tmp_path / "arr.json"))  # type: ignore[arg-type]


def test_converted_wire_spans_build_a_replay_graph(tmp_path: Path) -> None:
    """End to end: wire capture -> spans -> raw calls -> replay graph."""
    tools = [{"type": "function", "function": {"name": "run", "description": "run it", "parameters": {}}}]
    tool_calls = [{"type": "function", "id": "c1", "function": {"name": "run", "arguments": "{}"}}]
    records = [
        chat_record(content=None, tool_calls=tool_calls, tools=tools),
        chat_record(content="done", tools=tools),
    ]
    f = write_jsonl(tmp_path / "calls.jsonl", records)

    trace = convert_wire_file(f)
    calls, _ = build_raw_calls(trace["spans"], include_errors=False)
    graph = build_graph(calls, source_file=str(f))

    assert len(calls) == 2
    assert len(graph.events) == 2
    assert graph.root_event_ids


# --------------------------------------------------------------------------------------
# CLI helpers
# --------------------------------------------------------------------------------------


def test_flatten_output_name_joins_nested_path(tmp_path: Path) -> None:
    root = tmp_path / "captures"
    nested = root / "aime" / "codex" / "bifrost" / "2" / "model"
    nested.mkdir(parents=True)
    f = nested / "calls.jsonl"
    f.touch()
    assert flatten_output_name(f, root) == "aime_codex_bifrost_2_model_calls.json"


# --------------------------------------------------------------------------------------
# Record-based helpers (shared by local files and remote objects)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "record,name,expected",
    [
        ({"path": "/v1/chat/completions", "request": "{}"}, "calls.jsonl", FORMAT_CHAT_COMPLETIONS_WIRE),
        ({"path": "/v1/responses", "request": "{}"}, "calls.jsonl.zst", FORMAT_RESPONSES_WIRE),
        ({"path": "/anthropic", "wire": "anthropic", "request": "{}"}, "calls.jsonl", FORMAT_ANTHROPIC_WIRE),
        ({"spans": []}, "t.jsonl.zst", FORMAT_OTEL_JSONL),
        ({"spans": []}, "t.json", FORMAT_OTEL_JSON),
    ],
)
def test_detect_from_record_matches_file_detection(
    tmp_path: Path, record: Dict[str, object], name: str, expected: str
) -> None:
    from pathlib import PurePosixPath

    from inference_perf.datagen.replay.wire_trace_converter import detect_trace_format_from_record

    assert detect_trace_format_from_record(record, PurePosixPath("bucket/dir") / name) == expected
    plain = tmp_path / name.removesuffix(".zst")
    plain.write_text(json.dumps(record) + "\n")
    assert detect_trace_format(plain) == expected


def test_detect_from_record_none_is_empty_file() -> None:
    from pathlib import PurePosixPath

    from inference_perf.datagen.replay.wire_trace_converter import detect_trace_format_from_record

    with pytest.raises(ValueError, match="k/calls.jsonl: file is empty"):
        detect_trace_format_from_record(None, PurePosixPath("k/calls.jsonl"))


def test_trace_id_from_record_header_and_fallback() -> None:
    import hashlib

    from inference_perf.datagen.replay.wire_trace_converter import trace_id_from_record

    with_header = {"headers": {"session_id": "abcd-ef01"}}
    assert trace_id_from_record(with_header, "s3://b/k") == "abcdef01"
    expected = hashlib.sha256(b"s3://b/k").hexdigest()[:32]
    assert trace_id_from_record({"headers": {}}, "s3://b/k") == expected
    assert trace_id_from_record(None, "s3://b/k") == expected


# --------------------------------------------------------------------------------------
# Edge cases, conversion helpers, file I/O, and CLI
# --------------------------------------------------------------------------------------


# write_converted_trace creates parent directories, writes formatted OTel JSON, and returns the trace.
def test_write_converted_trace_creates_parent_dirs_and_writes_json(tmp_path: Path) -> None:
    inp = tmp_path / "calls.jsonl"
    inp.write_text(json.dumps(chat_record(content="hi there")) + "\n", encoding="utf-8")
    out = tmp_path / "nested" / "dir" / "trace.json"

    trace = wire_trace_converter.write_converted_trace(inp, out)

    assert out.exists()
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["trace_id"] == trace["trace_id"]
    assert written["span_count"] == 1


# iter_otel_jsonl_traces skips blank lines, rejects invalid JSON, and rejects non-object JSON lines.
def test_iter_otel_jsonl_traces_handles_blanks_and_rejects_bad_lines(tmp_path: Path) -> None:
    good = tmp_path / "good.jsonl"
    good.write_text('\n{"spans": []}\n   \n{"spans": [1]}\n', encoding="utf-8")
    assert list(iter_otel_jsonl_traces(good)) == [{"spans": []}, {"spans": [1]}]

    bad_json = tmp_path / "bad_json.jsonl"
    bad_json.write_text("{not-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        list(iter_otel_jsonl_traces(bad_json))

    not_obj = tmp_path / "not_obj.jsonl"
    not_obj.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected a JSON object, got list"):
        list(iter_otel_jsonl_traces(not_obj))


# iter_wire_spans skips blank lines and non-dict JSON lines; derive_trace_id falls back on invalid JSON.
def test_iter_wire_spans_and_derive_trace_id_edge_cases(tmp_path: Path) -> None:
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text("\n[1, 2]\n" + json.dumps(chat_record(content="ok")) + "\n", encoding="utf-8")
    spans = list(wire_trace_converter.iter_wire_spans(mixed, "trace-123"))
    assert len(spans) == 1

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{broken", encoding="utf-8")
    tid = derive_trace_id(corrupt)
    assert len(tid) == 32

    empty_json = tmp_path / "empty.json"
    empty_json.write_text("   ", encoding="utf-8")
    assert wire_trace_converter._probe_file(empty_json) is None

    non_obj_jsonl = tmp_path / "list.jsonl"
    non_obj_jsonl.write_text("[1]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected a JSON object, got list"):
        wire_trace_converter._first_json_line(non_obj_jsonl)


# _parse_chat_completions_response rejects malformed SSE streams (non-string, non-dict choice/delta,
# trailing data after [DONE], duplicate finish after finished choice) and preserves explicit delta role.
def test_parse_chat_completions_response_edge_cases() -> None:
    parse = wire_trace_converter._parse_chat_completions_response

    assert parse(123) is None  # non-str, non-dict
    assert parse("data: \ndata: [DONE]\n") is None  # blank payload + no finished choice
    assert parse('data: {"choices": ["bad"]}\ndata: [DONE]\n') is None
    assert parse('data: {"choices": [{"index": "x", "delta": {}}]}\ndata: [DONE]\n') is None
    assert parse('data: {"choices": [{"index": 0, "delta": "bad"}]}\ndata: [DONE]\n') is None
    assert (
        parse(
            'data: {"choices": [{"index": 0, "delta": {"content": "a"}, "finish_reason": "stop"}]}\n'
            'data: {"choices": [{"index": 0, "delta": {"content": "b"}, "finish_reason": null}]}\n'
            "data: [DONE]\n"
        )
        is None
    )
    assert (
        parse(
            'data: {"choices": [{"index": 0, "delta": {"content": "a"}, "finish_reason": "stop"}]}\n'
            "data: [DONE]\n"
            'data: {"choices": []}\n'
        )
        is None
    )

    # Valid SSE setting explicit role on first delta and inert post-finish usage chunk.
    valid_sse = (
        'data: {"id": "c1", "model": "m", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}]}\n'
        'data: {"choices": [{"index": 0, "delta": {}, "finish_reason": null}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}\n'
        "data: [DONE]\n"
    )
    parsed = parse(valid_sse)
    assert parsed is not None
    assert parsed["choices"][0]["message"] == {"role": "assistant", "content": "hi"}
    assert parsed["usage"] == {"prompt_tokens": 3, "completion_tokens": 1}


# Chat, Responses, and Anthropic conversion helpers ignore malformed non-dict elements and handle string blocks.
def test_conversion_helper_edge_cases() -> None:
    # _text_from_content and _text_parts with string, mixed-list, None, and scalar inputs.
    assert wire_trace_converter._text_from_content("raw") == "raw"
    assert wire_trace_converter._text_from_content(["a", {"type": "text", "text": "b"}]) == "a\nb"
    assert wire_trace_converter._text_from_content(None) == ""
    assert wire_trace_converter._text_from_content(42) == "42"
    assert wire_trace_converter._text_parts(["hello", ""]) == [{"type": "text", "content": "hello"}]

    # _convert_chat_messages skips non-dict messages and non-dict tool_calls entries.
    chat_msgs = wire_trace_converter._convert_chat_messages(
        [
            "not-a-dict",
            {
                "role": "assistant",
                "content": "calling",
                "tool_calls": [
                    "bad-tc",
                    {"id": "tc1", "function": {"name": "lookup", "arguments": '{"k": 1}'}},
                ],
            },
        ]
    )
    assert len(chat_msgs) == 1
    assert len(chat_msgs[0]["parts"]) == 2

    # _anthropic_blocks_to_parts accepts bare strings and skips empty strings / non-dicts.
    anth_parts = wire_trace_converter._anthropic_blocks_to_parts(["hello", "", 42, {"type": "text", "text": "world"}])
    assert anth_parts == [{"type": "text", "content": "hello"}, {"type": "text", "content": "world"}]
    assert wire_trace_converter._convert_anthropic_messages(None, ["skip-me"]) == []
    assert wire_trace_converter._convert_anthropic_output({"content": []}, "end_turn") is None
    assert wire_trace_converter._extract_anthropic_tool_defs(["skip-me"]) == []

    # _convert_chat_output handles empty choices, non-dict tool_calls, and empty parts.
    assert wire_trace_converter._convert_chat_output({"choices": []}) == (None, None)
    assert wire_trace_converter._convert_chat_output(
        {"choices": [{"finish_reason": "stop", "message": {"content": None}}]}
    ) == (
        None,
        "stop",
    )
    msg, fr = wire_trace_converter._convert_chat_output(
        {"choices": [{"finish_reason": "stop", "message": {"content": "ok", "tool_calls": ["bad"]}}]}
    )
    assert msg is not None and fr == "stop"

    # _convert_responses_input/output, _extract_tool_defs, and _parse_arguments fallbacks.
    assert wire_trace_converter._convert_responses_input(123) == []
    assert wire_trace_converter._convert_responses_input(["not-a-dict"]) == []
    assert wire_trace_converter._extract_tool_defs(["not-a-dict"], nested=True) == []
    assert wire_trace_converter._parse_arguments(123) == {}
    assert list(wire_trace_converter._iter_sse_json_events("data: \ndata: {bad\n")) == []
    assert wire_trace_converter._has_sse_terminal_event("data: {}\n", "response.completed") is False


# _cli handles single-file conversion, directory batch conversion (with errors), missing path, and empty dir.
def test_cli_single_file_batch_and_error_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    single_in = tmp_path / "one.jsonl"
    single_in.write_text(json.dumps(chat_record(content="hello")) + "\n", encoding="utf-8")
    single_out = tmp_path / "one_out.json"

    monkeypatch.setattr(sys, "argv", ["wire_trace_converter", "--input", str(single_in), "-o", str(single_out)])
    assert wire_trace_converter._cli() == 0
    assert single_out.exists()
    assert "1 spans" in capsys.readouterr().out

    # Nonexistent input returns 1.
    monkeypatch.setattr(sys, "argv", ["wire_trace_converter", "--input", str(tmp_path / "missing.jsonl")])
    assert wire_trace_converter._cli() == 1
    assert "does not exist" in capsys.readouterr().out

    # Empty directory returns 1.
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    monkeypatch.setattr(sys, "argv", ["wire_trace_converter", "--input", str(empty_dir)])
    assert wire_trace_converter._cli() == 1
    assert "No .jsonl files found" in capsys.readouterr().out

    # Batch directory with one valid file and one invalid JSON file returns 1 after converting the valid file.
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    (batch_dir / "good.jsonl").write_text(json.dumps(chat_record(content="ok")) + "\n", encoding="utf-8")
    (batch_dir / "bad.jsonl").write_text("{broken\n", encoding="utf-8")
    out_dir = tmp_path / "batch_out"

    monkeypatch.setattr(sys, "argv", ["wire_trace_converter", "--input", str(batch_dir), "-o", str(out_dir)])
    assert wire_trace_converter._cli() == 1
    out_text = capsys.readouterr().out
    assert "1 ok, 1 errors" in out_text
    assert (out_dir / "good.json").exists()

    # Clean batch directory (remove bad file) returns 0.
    (batch_dir / "bad.jsonl").unlink()
    monkeypatch.setattr(sys, "argv", ["wire_trace_converter", "--input", str(batch_dir), "-o", str(out_dir)])
    assert wire_trace_converter._cli() == 0
    assert "1 ok, 0 errors" in capsys.readouterr().out
