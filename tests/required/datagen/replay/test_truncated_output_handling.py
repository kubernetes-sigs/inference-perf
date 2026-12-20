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

"""Replay handling for a predecessor turn the server stopped for length (#1072).

A reasoning model can spend the recorded `max_tokens` budget on reasoning and
stop with `finish_reason: "length"` before producing the recorded shape: no
visible text, or no tool call where the recording made one. That truncated
message must not silently become the successor's history. The opt-in
`truncated_output_handling` knob substitutes the recorded assistant message
(`use_recorded`) or fails the successor (`fail`); the default `none` leaves
the truncated message in place, exactly as upstream main does.
"""

from __future__ import annotations

import json
from typing import AsyncGenerator, Dict, List, Mapping
from unittest.mock import AsyncMock, MagicMock

import pytest

from inference_perf.apis.base import LazyLoadInferenceAPIData
from inference_perf.apis.chat import ChatMessage
from inference_perf.config import APIConfig, APIType
from inference_perf.config.datagen.replay import (
    BadToolCallHandling,
    OTelTraceReplayConfig,
    SessionReplayConfig,
    SyntheticAgenticConfig,
    TraceLabTraceReplayConfig,
    TruncatedOutputHandling,
    WekaTraceReplayConfig,
)
from inference_perf.datagen.replay.replay_graph_session_datagen import (
    EventOutputRegistry,
    ReplayGraphSessionGeneratorBase,
    ReplaySessionEvent,
    SessionAnthropicMessagesAPIData,
    SessionChatCompletionAPIData,
    SessionFailureCause,
    WorkerSessionTracker,
)
from inference_perf.datagen.replay.replay_graph_types import InputSegment

PREDECESSOR = "session_0:event_0"
SUCCESSOR = "session_0:event_1"
RECORDED_TOOL_CALL: Dict[str, object] = {
    "id": "call_recorded",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"location": "Paris"}'},
}
MALFORMED_TOOL_CALL: Dict[str, object] = {
    "id": "call_recorded",
    "type": "function",
    "function": {"name": "get_weather", "arguments": "</parameter></function>"},
}
RECORDED_ANSWER = "The weather in Paris is sunny."


def _tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.count_tokens = lambda text, **kw: max(1, len((text or "").split()))
    return tokenizer


def _config(streaming: bool, api_type: APIType = APIType.Chat) -> APIConfig:
    return APIConfig(type=api_type, streaming=streaming)


def _recorded_chat_message(recorded_message: Dict[str, object]) -> ChatMessage:
    """The recorded assistant turn as the wire ChatMessage of a replayed event."""
    raw_content = recorded_message.get("content")
    raw_tool_calls = recorded_message.get("tool_calls")
    return ChatMessage(
        role=str(recorded_message.get("role")),
        content=raw_content if isinstance(raw_content, str) else None,
        tool_calls=raw_tool_calls if isinstance(raw_tool_calls, list) else None,
    )


def _make_api_data(
    registry: EventOutputRegistry,
    tracker: WorkerSessionTracker,
    *,
    recorded_message: Dict[str, object],
    expected_tool_call: bool,
    handling: TruncatedOutputHandling,
    disable_output_substitution: bool = False,
    bad_tool_call_handling: BadToolCallHandling = BadToolCallHandling.NONE,
) -> SessionChatCompletionAPIData:
    """Two-event chain: event_0 produces a turn; event_1 replays it from the output segment."""
    return SessionChatCompletionAPIData(
        messages=[ChatMessage(role="user", content="What is the weather?"), _recorded_chat_message(recorded_message)],
        max_tokens=50,
        event_id=SUCCESSOR,
        registry=registry,
        worker_tracker=tracker,
        completion_queue=None,
        total_events_in_session=2,
        predecessor_event_ids=[PREDECESSOR],
        input_segments=[
            InputSegment(type="unique", message_count=1, token_count=5),
            InputSegment(type="output", message_count=1, token_count=10, source_event_id=PREDECESSOR),
        ],
        original_messages=[{"role": "user", "content": "What is the weather?"}, recorded_message],
        override_tool_call_max_tokens=False,
        expected_output_is_tool_call=expected_tool_call,
        truncated_output_handling=handling,
        disable_output_substitution=disable_output_substitution,
        bad_tool_call_handling=bad_tool_call_handling,
    )


def _record_live_turn(
    registry: EventOutputRegistry,
    message: Dict[str, object],
    *,
    finish_reason: str | None = "length",
    text: str = "",
) -> None:
    """Seed the registry with the predecessor's live message and its finish reason."""
    registry.record(PREDECESSOR, text, [], output_message=message, finish_reason=finish_reason)


def _unary_response(body: Mapping[str, object]) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=body)
    return response


def _streaming_response(frames: List[Dict[str, object]]) -> MagicMock:
    payload = b"".join(f"data: {json.dumps(frame)}\n\n".encode() for frame in frames) + b"data: [DONE]\n\n"

    async def iter_any() -> AsyncGenerator[bytes, None]:
        yield payload

    response = MagicMock()
    response.status = 200
    response.headers = {"content-type": "text/event-stream"}
    response.content.iter_any = iter_any
    return response


def _process_response_api_data(registry: EventOutputRegistry) -> SessionChatCompletionAPIData:
    return SessionChatCompletionAPIData(
        messages=[ChatMessage(role="user", content="hi")],
        max_tokens=50,
        event_id=PREDECESSOR,
        registry=registry,
        worker_tracker=WorkerSessionTracker(),
        completion_queue=None,
        total_events_in_session=1,
        predecessor_event_ids=[],
    )


# OTel replay preserves existing behavior unless the mitigation is enabled.
def test_default_handling_is_none() -> None:
    assert OTelTraceReplayConfig(trace_files=["trace.json"]).truncated_output_handling == TruncatedOutputHandling.NONE


# Non-OTel replay configs must not expose the flag through their model fields.
@pytest.mark.parametrize(
    "config_class", [SessionReplayConfig, WekaTraceReplayConfig, TraceLabTraceReplayConfig, SyntheticAgenticConfig]
)
def test_truncated_handling_is_not_exposed_outside_otel(config_class: type[SessionReplayConfig]) -> None:
    assert "truncated_output_handling" not in config_class.model_fields


# A recorded tool call is restored if the length-stopped turn produced none,
# regardless of whether the live response is empty or contains only prose.
@pytest.mark.parametrize("live_content", ["", "I will check the weather."])
async def test_truncated_tool_call_substitutes_recorded_message(live_content: str) -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    _record_live_turn(registry, {"role": "assistant", "content": live_content, "reasoning_content": "thinking"})

    api_data = _make_api_data(
        registry,
        tracker,
        recorded_message={"role": "assistant", "content": None, "tool_calls": [RECORDED_TOOL_CALL]},
        expected_tool_call=True,
        handling=TruncatedOutputHandling.USE_RECORDED,
    )
    await api_data.wait_for_predecessors_and_substitute()

    assert not api_data.skip_request
    assert not registry.is_event_failed(SUCCESSOR)
    assert api_data.messages[1].tool_calls == [RECORDED_TOOL_CALL]
    assert tracker.get_session_recorded_substitution_event_ids("session_0") == ["event_0"]
    assert api_data._substitution_failure_reason is None


# A recorded text answer replaced by an empty live turn (reasoning consumed the
# budget) is repaired the same way, so the next turn sees a full answer.
@pytest.mark.asyncio
async def test_truncated_text_substitutes_recorded_message() -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    _record_live_turn(registry, {"role": "assistant", "content": "", "reasoning_content": "thinking"})

    api_data = _make_api_data(
        registry,
        tracker,
        recorded_message={"role": "assistant", "content": RECORDED_ANSWER},
        expected_tool_call=False,
        handling=TruncatedOutputHandling.USE_RECORDED,
    )
    await api_data.wait_for_predecessors_and_substitute()

    assert not api_data.skip_request
    assert api_data.messages[1].content == RECORDED_ANSWER
    assert tracker.get_session_recorded_substitution_event_ids("session_0") == ["event_0"]


# `fail` scores the truncated turn as the failure it is instead of repairing it:
# the successor is skipped, the event is failed, and the cause is reportable.
@pytest.mark.asyncio
async def test_truncated_turn_fails_event_when_handling_fail() -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    _record_live_turn(registry, {"role": "assistant", "content": ""})

    api_data = _make_api_data(
        registry,
        tracker,
        recorded_message={"role": "assistant", "content": None, "tool_calls": [RECORDED_TOOL_CALL]},
        expected_tool_call=True,
        handling=TruncatedOutputHandling.FAIL,
    )
    await api_data.wait_for_predecessors_and_substitute()

    assert api_data.skip_request
    assert registry.is_event_failed(SUCCESSOR)
    assert api_data._substitution_failure_cause == SessionFailureCause.TRUNCATED_OUTPUT
    assert api_data._substitution_failure_reason is not None
    assert "truncated" in api_data._substitution_failure_reason
    assert tracker.get_session_recorded_substitution_event_ids("session_0") == []


# Default `none` must not intervene: the truncated live turn is appended as-is,
# matching upstream main byte for byte.
@pytest.mark.asyncio
async def test_truncated_turn_passes_through_when_handling_none() -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    _record_live_turn(registry, {"role": "assistant", "content": ""})

    api_data = _make_api_data(
        registry,
        tracker,
        recorded_message={"role": "assistant", "content": None, "tool_calls": [RECORDED_TOOL_CALL]},
        expected_tool_call=True,
        handling=TruncatedOutputHandling.NONE,
    )
    await api_data.wait_for_predecessors_and_substitute()

    assert not api_data.skip_request
    assert not registry.is_event_failed(SUCCESSOR)
    assert api_data.messages[1].tool_calls is None
    assert api_data.messages[1].content == ""
    assert tracker.get_session_recorded_substitution_event_ids("session_0") == []


# With `disable_output_substitution` the recorded messages go on the wire, so
# there is no truncated live turn to repair and the knob must stay inert.
@pytest.mark.asyncio
async def test_handling_is_inert_when_substitution_is_disabled() -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    _record_live_turn(registry, {"role": "assistant", "content": ""})

    api_data = _make_api_data(
        registry,
        tracker,
        recorded_message={"role": "assistant", "content": None, "tool_calls": [RECORDED_TOOL_CALL]},
        expected_tool_call=True,
        handling=TruncatedOutputHandling.FAIL,
        disable_output_substitution=True,
    )
    await api_data.wait_for_predecessors_and_substitute()

    assert not api_data.skip_request
    assert not registry.is_event_failed(SUCCESSOR)
    assert api_data.messages[1].tool_calls == [RECORDED_TOOL_CALL]
    assert tracker.get_session_recorded_substitution_event_ids("session_0") == []


# A length-stopped turn that still made the recorded tool call is a usable
# answer; it must be kept, not overwritten with the recording.
@pytest.mark.asyncio
async def test_length_stop_with_recorded_shape_is_not_substituted() -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    live_call = {
        "id": "call_live",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"location": "Paris"}'},
    }
    _record_live_turn(registry, {"role": "assistant", "tool_calls": [live_call]})

    api_data = _make_api_data(
        registry,
        tracker,
        recorded_message={"role": "assistant", "content": None, "tool_calls": [RECORDED_TOOL_CALL]},
        expected_tool_call=True,
        handling=TruncatedOutputHandling.USE_RECORDED,
    )
    await api_data.wait_for_predecessors_and_substitute()

    assert api_data.messages[1].tool_calls == [live_call]
    assert tracker.get_session_recorded_substitution_event_ids("session_0") == []


# Empty live text without a length stop is kept, including a missing reason.
@pytest.mark.parametrize("finish_reason", ["stop", None])
async def test_non_length_stop_is_not_substituted(finish_reason: str | None) -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    _record_live_turn(registry, {"role": "assistant", "content": ""}, finish_reason=finish_reason)

    api_data = _make_api_data(
        registry,
        tracker,
        recorded_message={"role": "assistant", "content": RECORDED_ANSWER},
        expected_tool_call=False,
        handling=TruncatedOutputHandling.USE_RECORDED,
    )
    await api_data.wait_for_predecessors_and_substitute()

    assert api_data.messages[1].content == ""
    assert tracker.get_session_recorded_substitution_event_ids("session_0") == []


# Neither turn has visible content or a tool call, so even `fail` keeps the live turn.
async def test_empty_recorded_text_is_not_a_shape_mismatch() -> None:
    registry = EventOutputRegistry()
    _record_live_turn(registry, {"role": "assistant", "content": ""})
    api_data = _make_api_data(
        registry,
        WorkerSessionTracker(),
        recorded_message={"role": "assistant", "content": ""},
        expected_tool_call=False,
        handling=TruncatedOutputHandling.FAIL,
    )
    await api_data.wait_for_predecessors_and_substitute()

    assert not api_data.skip_request
    assert api_data.messages[1].content == ""


# A tool call emitted before a length stop counts as present even with partial
# JSON. The bad-tool-call policy alone decides whether to repair it.
@pytest.mark.parametrize("bad_tool_handling", [BadToolCallHandling.NONE, BadToolCallHandling.USE_RECORDED])
async def test_length_stop_mid_tool_json_uses_bad_tool_call_policy(bad_tool_handling: BadToolCallHandling) -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    partial_call = {
        "id": "call_live",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"location":'},
    }
    _record_live_turn(registry, {"role": "assistant", "tool_calls": [partial_call]})
    api_data = _make_api_data(
        registry,
        tracker,
        recorded_message={"role": "assistant", "content": None, "tool_calls": [RECORDED_TOOL_CALL]},
        expected_tool_call=True,
        handling=TruncatedOutputHandling.FAIL,
        bad_tool_call_handling=bad_tool_handling,
    )
    await api_data.wait_for_predecessors_and_substitute()

    assert not api_data.skip_request
    repaired = bad_tool_handling == BadToolCallHandling.USE_RECORDED
    assert api_data.messages[1].tool_calls == [RECORDED_TOOL_CALL if repaired else partial_call]
    assert tracker.get_session_recorded_substitution_event_ids("session_0") == (["event_0"] if repaired else [])


# A partial answer is still the model's answer. The issue is about turns with
# none of the recorded shape; replacing visible text would change the workload.
@pytest.mark.asyncio
async def test_truncated_partial_text_is_not_substituted() -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    _record_live_turn(registry, {"role": "assistant", "content": "The weather in"}, text="The weather in")

    api_data = _make_api_data(
        registry,
        tracker,
        recorded_message={"role": "assistant", "content": RECORDED_ANSWER},
        expected_tool_call=False,
        handling=TruncatedOutputHandling.USE_RECORDED,
    )
    await api_data.wait_for_predecessors_and_substitute()

    assert api_data.messages[1].content == "The weather in"
    assert tracker.get_session_recorded_substitution_event_ids("session_0") == []


# If the trace itself carries malformed tool arguments, substituting them would
# only move the broken turn one hop; the event fails like the existing path.
@pytest.mark.asyncio
async def test_truncated_turn_with_malformed_recorded_fallback_fails() -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    _record_live_turn(registry, {"role": "assistant", "content": ""})

    api_data = _make_api_data(
        registry,
        tracker,
        recorded_message={"role": "assistant", "content": None, "tool_calls": [MALFORMED_TOOL_CALL]},
        expected_tool_call=True,
        handling=TruncatedOutputHandling.USE_RECORDED,
    )
    await api_data.wait_for_predecessors_and_substitute()

    assert api_data.skip_request
    assert registry.is_event_failed(SUCCESSOR)
    assert api_data._substitution_failure_cause == SessionFailureCause.RECORDED_FALLBACK_MALFORMED
    assert tracker.get_session_recorded_substitution_event_ids("session_0") == []


# Anthropic spells the length stop `max_tokens`; replay must treat it like
# OpenAI's `length` so the same mitigation works on that API.
@pytest.mark.asyncio
async def test_anthropic_max_tokens_stop_is_truncated() -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    _record_live_turn(registry, {"role": "assistant", "content": ""}, finish_reason="max_tokens")

    api_data = _make_api_data(
        registry,
        tracker,
        recorded_message={"role": "assistant", "content": None, "tool_calls": [RECORDED_TOOL_CALL]},
        expected_tool_call=True,
        handling=TruncatedOutputHandling.USE_RECORDED,
    )
    await api_data.wait_for_predecessors_and_substitute()

    assert api_data.messages[1].tool_calls == [RECORDED_TOOL_CALL]
    assert tracker.get_session_recorded_substitution_event_ids("session_0") == ["event_0"]


# The unary chat path must keep the server's finish reason with the registered
# message, otherwise substitution cannot distinguish a truncated turn.
@pytest.mark.asyncio
async def test_unary_chat_process_response_records_finish_reason() -> None:
    registry = EventOutputRegistry()
    api_data = _process_response_api_data(registry)
    body = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "", "reasoning_content": "thinking"},
                "finish_reason": "length",
            }
        ]
    }

    await api_data.process_response(_unary_response(body), _config(streaming=False), _tokenizer())

    assert registry.get_finish_reason_by_event_id(PREDECESSOR) == "length"
    # The stored assistant message is the wire message: no finish_reason key.
    assert "finish_reason" not in (registry.get_message_by_event_id(PREDECESSOR) or {})


# The streaming path receives finish_reason on the last content frame, so the
# parser must surface it to the replay registry.
@pytest.mark.asyncio
async def test_streaming_chat_process_response_records_finish_reason() -> None:
    registry = EventOutputRegistry()
    api_data = _process_response_api_data(registry)
    frames: List[Dict[str, object]] = [
        {"choices": [{"delta": {"reasoning_content": "thinking"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
    ]

    await api_data.process_response(_streaming_response(frames), _config(streaming=True), _tokenizer())

    assert registry.get_finish_reason_by_event_id(PREDECESSOR) == "length"


# Lazy-loaded OTel events get the configured policy; other replay stays at none.
@pytest.mark.parametrize("is_otel", [True, False])
def test_load_lazy_data_propagates_truncated_handling(is_otel: bool) -> None:
    gen = object.__new__(ReplayGraphSessionGeneratorBase)
    gen.replay_config = (
        OTelTraceReplayConfig(trace_files=["trace.json"], truncated_output_handling=TruncatedOutputHandling.FAIL)
        if is_otel
        else SessionReplayConfig()
    )
    gen.output_registry = EventOutputRegistry()
    gen.worker_tracker = WorkerSessionTracker()
    gen.session_completion_queue = None
    gen.session_graph_state = {}
    gen.num_workers = 1
    gen.all_events = [
        ReplaySessionEvent(
            call_id="call_0",
            event_id="session_0:event_0",
            session_index=0,
            t_start_ms=0,
            t_end_ms=1,
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            expected_output="ok",
            input_segments=[InputSegment(type="unique", message_count=1, token_count=1)],
            expected_output_tokens=2,
            temperature=None,
            max_tokens_recorded=None,
        )
    ]

    event = gen.load_lazy_data(LazyLoadInferenceAPIData(data_index=0))

    assert isinstance(event, SessionChatCompletionAPIData)
    assert event.truncated_output_handling == (TruncatedOutputHandling.FAIL if is_otel else TruncatedOutputHandling.NONE)


# Anthropic puts the stop reason on the unary body or a streaming message_delta.
# Both must store it as metadata without adding it to the replayed message.
@pytest.mark.parametrize("streaming", [False, True])
async def test_anthropic_process_response_records_stop_reason(streaming: bool) -> None:
    registry = EventOutputRegistry()
    api_data = SessionAnthropicMessagesAPIData(
        messages=[ChatMessage(role="user", content="hi")],
        event_id=PREDECESSOR,
        registry=registry,
        worker_tracker=WorkerSessionTracker(),
        completion_queue=None,
        total_events_in_session=1,
    )

    if streaming:
        response = _streaming_response(
            [
                {"type": "message_start", "message": {"content": [], "stop_reason": None, "usage": {"input_tokens": 1}}},
                {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 1}},
                {"type": "message_stop"},
            ]
        )
    else:
        response = _unary_response({"content": [], "stop_reason": "max_tokens"})
    await api_data.process_response(response, _config(streaming=streaming, api_type=APIType.AnthropicMessages), _tokenizer())

    assert registry.get_finish_reason_by_event_id(PREDECESSOR) == "max_tokens"
    assert "stop_reason" not in (registry.get_message_by_event_id(PREDECESSOR) or {})
