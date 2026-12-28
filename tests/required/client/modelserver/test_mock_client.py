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
"""The mock client records what the real client records, including cancellations."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from inference_perf.apis import (
    ChatCompletionAPIData,
    ChatMessage,
    CompletionAPIData,
    TGIGenerateAPIData,
    VLLMGenerateAPIData,
    VLLMGenerativeScoringAPIData,
)
from inference_perf.apis.base import CLIENT_CANCEL_MESSAGE, CLIENT_CANCELLED_ERROR_TYPE, STAGE_TEARDOWN_CANCELLED_ERROR_TYPE
from inference_perf.apis.user_session import LocalUserSession, UserSessionCompletionAPIData
from inference_perf.client.modelserver.mock_client import MockModelServerClient
from inference_perf.config import APIConfig, APIType, VLLMGenerativeScoringConfig
from inference_perf.config.apis.config import ResponseFormat, ResponseFormatType


# A mock request with 60s latency, cancelled 50ms in. Expects one metric recorded
# as a StageTeardownCancelled failure for stage 2, and the cancellation re-raised.
@pytest.mark.asyncio
async def test_cancelled_in_flight_request_is_recorded_then_reraised() -> None:
    collector = MagicMock()
    client = MockModelServerClient(collector, APIConfig(type=APIType.Completion), mock_latency=60)
    data = MagicMock()
    data.to_request_body = AsyncMock(return_value={"prompt": "x"})

    task = asyncio.create_task(client.process_request(data, stage_id=2, scheduled_time=0.0))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    collector.record_metric.assert_called_once()
    metric = collector.record_metric.call_args[0][0]
    assert metric.stage_id == 2
    assert metric.error.error_type == STAGE_TEARDOWN_CANCELLED_ERROR_TYPE


# The same request cancelled with the client-cancel message, as a client-side cancel sends it.
# Expects one metric recorded as ClientCancelled, not StageTeardownCancelled, and the cancellation re-raised.
@pytest.mark.asyncio
async def test_request_the_client_cancels_is_recorded_as_client_cancelled() -> None:
    collector = MagicMock()
    client = MockModelServerClient(collector, APIConfig(type=APIType.Completion), mock_latency=60)
    data = MagicMock()
    data.to_request_body = AsyncMock(return_value={"prompt": "x"})

    task = asyncio.create_task(client.process_request(data, stage_id=2, scheduled_time=0.0))
    await asyncio.sleep(0.05)
    task.cancel(CLIENT_CANCEL_MESSAGE)
    with pytest.raises(asyncio.CancelledError):
        await task

    collector.record_metric.assert_called_once()
    assert collector.record_metric.call_args[0][0].error.error_type == CLIENT_CANCELLED_ERROR_TYPE


# A mock request whose data carries labels {"tenant": "a"} and completes at once.
# Expects the recorded metric to carry the same labels and no error.
@pytest.mark.asyncio
async def test_successful_request_records_request_labels() -> None:
    collector = MagicMock()
    client = MockModelServerClient(collector, APIConfig(type=APIType.Completion), mock_latency=0)
    data = MagicMock()
    data.to_request_body = AsyncMock(return_value={"prompt": "x"})
    data.labels = {"tenant": "a"}

    await client.process_request(data, stage_id=0, scheduled_time=0.0)

    metric = collector.record_metric.call_args[0][0]
    assert metric.error is None
    assert metric.info.labels == {"tenant": "a"}


# A labelled mock request with 60s latency, cancelled 50ms in.
# Expects the StageTeardownCancelled metric to carry the labels {"tenant": "a"} and the
# request body {"prompt": "x"} as its request_data.
@pytest.mark.asyncio
async def test_cancelled_request_records_request_labels() -> None:
    collector = MagicMock()
    client = MockModelServerClient(collector, APIConfig(type=APIType.Completion), mock_latency=60)
    data = MagicMock()
    data.to_request_body = AsyncMock(return_value={"prompt": "x"})
    data.labels = {"tenant": "a"}

    task = asyncio.create_task(client.process_request(data, stage_id=0, scheduled_time=0.0))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    metric = collector.record_metric.call_args[0][0]
    assert metric.error.error_type == STAGE_TEARDOWN_CANCELLED_ERROR_TYPE
    assert metric.info.labels == {"tenant": "a"}
    assert metric.request_data == json.dumps({"prompt": "x"})


# A labelled mock request with 1s latency under a 10ms timeout.
# Expects the TimeoutError metric to carry the labels {"tenant": "a"} and the request body
# {"prompt": "x"} as its request_data.
@pytest.mark.asyncio
async def test_timed_out_request_records_request_labels_and_body() -> None:
    collector = MagicMock()
    client = MockModelServerClient(collector, APIConfig(type=APIType.Completion), timeout=0.01, mock_latency=1)
    data = MagicMock()
    data.to_request_body = AsyncMock(return_value={"prompt": "x"})
    data.process_failure = AsyncMock(return_value=None)
    data.labels = {"tenant": "a"}

    await client.process_request(data, stage_id=0, scheduled_time=0.0)

    metric = collector.record_metric.call_args[0][0]
    assert metric.error.error_type == "TimeoutError"
    assert metric.info.labels == {"tenant": "a"}
    assert metric.request_data == json.dumps({"prompt": "x"})


# A mock request whose data carries no labels. Expects the recorded metric to have empty labels.
@pytest.mark.asyncio
async def test_request_without_labels_records_empty_labels() -> None:
    collector = MagicMock()
    client = MockModelServerClient(collector, APIConfig(type=APIType.Completion), mock_latency=0)
    data = MagicMock()
    data.to_request_body = AsyncMock(return_value={"prompt": "x"})
    data.labels = {}

    await client.process_request(data, stage_id=0, scheduled_time=0.0)

    assert collector.record_metric.call_args[0][0].info.labels == {}


# A request carrying a session, a wire session and a graph event, which succeeds, times out
# after 10ms, or is cancelled 50ms into a 60s latency. Expects the one recorded metric to
# carry all three ids, as the real client records them, whatever the outcome.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "timeout, mock_latency, cancel, expected_error",
    [
        (None, 0, False, None),
        (0.01, 1, False, "TimeoutError"),
        (None, 60, True, STAGE_TEARDOWN_CANCELLED_ERROR_TYPE),
    ],
    ids=["success", "timeout", "cancelled"],
)
async def test_request_records_session_and_event_identity(
    timeout: float | None, mock_latency: float, cancel: bool, expected_error: str | None
) -> None:
    collector = MagicMock()
    client = MockModelServerClient(collector, APIConfig(type=APIType.Completion), timeout=timeout, mock_latency=mock_latency)
    data = CompletionAPIData(prompt="x", session_id="trace0", request_session_id="conversation0", graph_event_id="event_000")

    task = asyncio.create_task(client.process_request(data, stage_id=0, scheduled_time=0.0))
    if cancel:
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        await task

    (metric,) = (call.args[0] for call in collector.record_metric.call_args_list)
    assert (metric.error.error_type if metric.error else None) == expected_error
    assert metric.session_id == "trace0"
    assert metric.request_session_id == "conversation0"
    assert metric.info.graph_event_id == "event_000"


# A request outside any session or graph. Expects the recorded metric to leave all three ids unset.
@pytest.mark.asyncio
async def test_request_without_session_records_no_identity() -> None:
    collector = MagicMock()
    client = MockModelServerClient(collector, APIConfig(type=APIType.Completion), mock_latency=0)

    await client.process_request(CompletionAPIData(prompt="x"), stage_id=0, scheduled_time=0.0)

    metric = collector.record_metric.call_args[0][0]
    assert metric.session_id is None
    assert metric.request_session_id is None
    assert metric.info.graph_event_id is None


# A chat request with one tool, on a config that sets api.response_format json_object and
# api.clean_tool_schemas. Expects the recorded request_data to be JSON with both options applied:
# response_format added, and the tool schema's "title" and "default" dropped.
@pytest.mark.asyncio
async def test_recorded_body_carries_the_api_config_options() -> None:
    collector = MagicMock()
    api_config = APIConfig(
        type=APIType.Chat,
        response_format=ResponseFormat(type=ResponseFormatType.JSON_OBJECT),
        clean_tool_schemas=True,
    )
    client = MockModelServerClient(collector, api_config, mock_latency=0)
    parameters = {"type": "object", "title": "Args", "properties": {"city": {"type": "string", "default": "Paris"}}}
    data = ChatCompletionAPIData(
        messages=[ChatMessage(role="user", content="hi")],
        tool_definitions=[{"type": "function", "function": {"name": "weather", "parameters": parameters}}],
    )

    await client.process_request(data, stage_id=0, scheduled_time=0.0)

    body = json.loads(collector.record_metric.call_args[0][0].request_data)
    assert body["response_format"] == {"type": "json_object"}
    assert body["tools"][0]["function"]["parameters"] == {"type": "object", "properties": {"city": {"type": "string"}}}


# `count` consecutive turns of one user session, "s", with prompts q0, q1, ...
def _session_turns(count: int) -> list[UserSessionCompletionAPIData]:
    return [UserSessionCompletionAPIData(prompt=f"q{i}", user_session_id="s", target_round=i) for i in range(count)]


# Two turns of one user session, sent one after the other under a 10ms timeout.
# Expects both to record a TimeoutError with their session and chat round: the first
# turn's failure releases the session's turn, so the second turn does not wait on it.
@pytest.mark.asyncio
async def test_timed_out_session_turn_releases_the_session_for_the_next_turn() -> None:
    LocalUserSession.clear_instances()
    collector = MagicMock()
    client = MockModelServerClient(collector, APIConfig(type=APIType.Completion), timeout=0.01, mock_latency=1)

    try:
        for turn in _session_turns(2):
            await asyncio.wait_for(client.process_request(turn, stage_id=0, scheduled_time=0.0), timeout=5)
    finally:
        LocalUserSession.clear_instances()

    metrics = [call.args[0] for call in collector.record_metric.call_args_list]
    assert [metric.error.error_type for metric in metrics] == ["TimeoutError"] * 2
    assert [metric.info.extra_info for metric in metrics] == [
        {"user_session": "s", "chat_round": 1},
        {"user_session": "s", "chat_round": 2},
    ]


# Two turns of one user session, sent one after the other with no latency.
# Expects both to succeed with their session and chat round recorded, and the second
# turn's prompt to continue from the first: completing a turn releases the session and
# carries its prompt into the context.
@pytest.mark.asyncio
async def test_completed_session_turn_releases_the_session_for_the_next_turn() -> None:
    LocalUserSession.clear_instances()
    collector = MagicMock()
    client = MockModelServerClient(collector, APIConfig(type=APIType.Completion), mock_latency=0)
    turns = _session_turns(2)

    try:
        for turn in turns:
            await asyncio.wait_for(client.process_request(turn, stage_id=0, scheduled_time=0.0), timeout=5)
    finally:
        LocalUserSession.clear_instances()

    metrics = [call.args[0] for call in collector.record_metric.call_args_list]
    assert [metric.error for metric in metrics] == [None, None]
    assert [metric.info.extra_info for metric in metrics] == [
        {"user_session": "s", "chat_round": 1},
        {"user_session": "s", "chat_round": 2},
    ]
    assert turns[1].prompt.split() == ["q0", "q1"]


# Two turns of one user session sent together, each with 100ms latency.
# Expects the second turn's recorded start to be no earlier than the first turn's end:
# the turns do not overlap, and the wait for the session is not counted as latency.
# Expects each turn to last the 100ms too, so the second did wait on the first.
@pytest.mark.asyncio
async def test_concurrent_session_turns_run_one_at_a_time() -> None:
    LocalUserSession.clear_instances()
    collector = MagicMock()
    client = MockModelServerClient(collector, APIConfig(type=APIType.Completion), mock_latency=0.1)

    try:
        await asyncio.wait_for(
            asyncio.gather(*(client.process_request(turn, stage_id=0, scheduled_time=0.0) for turn in _session_turns(2))),
            timeout=5,
        )
    finally:
        LocalUserSession.clear_instances()

    first, second = (call.args[0] for call in collector.record_metric.call_args_list)
    assert second.start_time >= first.end_time
    # 10ms under the latency, for the resolution of the event loop's clock.
    assert min(first.end_time - first.start_time, second.end_time - second.start_time) >= 0.09


# Turn 0 of a session is in flight with 60s latency and turn 1 waits for the session.
# Both are cancelled. Expects one StageTeardownCancelled metric, for turn 0 with its
# request body: the turn cancelled while it waited sent nothing and is not recorded.
@pytest.mark.asyncio
async def test_session_turn_cancelled_while_waiting_is_not_recorded() -> None:
    LocalUserSession.clear_instances()
    collector = MagicMock()
    client = MockModelServerClient(collector, APIConfig(type=APIType.Completion), mock_latency=60)

    try:
        tasks = [
            asyncio.create_task(client.process_request(turn, stage_id=0, scheduled_time=0.0)) for turn in _session_turns(2)
        ]
        await asyncio.sleep(0.05)
        for task in tasks:
            task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        LocalUserSession.clear_instances()

    assert all(isinstance(result, asyncio.CancelledError) for result in results)
    (metric,) = (call.args[0] for call in collector.record_metric.call_args_list)
    assert metric.error.error_type == STAGE_TEARDOWN_CANCELLED_ERROR_TYPE
    assert "q0" in metric.request_data


# A vllm_generate request of 3 token ids on the mock client, completing at once. Expects the client to take
# the API type and record the request without error, with the ids in the recorded request body.
@pytest.mark.asyncio
async def test_vllm_generate_request_runs_on_the_mock_client() -> None:
    collector = MagicMock()
    client = MockModelServerClient(collector, APIConfig(type=APIType.VLLMGenerate), mock_latency=0)

    await client.process_request(VLLMGenerateAPIData(token_ids=[5, 6, 7]), stage_id=0, scheduled_time=0.0)

    metric = collector.record_metric.call_args[0][0]
    assert metric.error is None
    assert json.loads(metric.request_data)["token_ids"] == [5, 6, 7]


# A vllm_generative_scoring request of 2 items on the mock client -> recorded without an error, with its items.
@pytest.mark.asyncio
async def test_vllm_generative_scoring_request_runs_on_the_mock_client() -> None:
    collector = MagicMock()
    api_config = APIConfig(
        type=APIType.VLLMGenerativeScoring, vllm_generative_scoring=VLLMGenerativeScoringConfig(label_token_ids=[7])
    )
    client = MockModelServerClient(collector, api_config, mock_latency=0)
    data = VLLMGenerativeScoringAPIData(query="q", items=["a", "b"], label_token_ids=[7])

    await client.process_request(data, stage_id=0, scheduled_time=0.0)

    metric = collector.record_metric.call_args[0][0]
    assert metric.error is None
    assert json.loads(metric.request_data)["items"] == ["a", "b"]


# A tgi_generate request on the mock client -> recorded without an error, with the body it built.
@pytest.mark.asyncio
async def test_tgi_generate_request_runs_on_the_mock_client() -> None:
    collector = MagicMock()
    client = MockModelServerClient(collector, APIConfig(type=APIType.TGIGenerate), mock_latency=0)

    await client.process_request(TGIGenerateAPIData(prompt="hi", max_tokens=4), stage_id=0, scheduled_time=0.0)

    metric = collector.record_metric.call_args[0][0]
    assert metric.error is None
    assert json.loads(metric.request_data)["inputs"] == "hi"
