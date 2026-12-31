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
"""Tests for asynchronous HTTP 202 Accepted enqueue + GET status polling."""

from __future__ import annotations

import asyncio
import json
from types import TracebackType
from typing import Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from inference_perf.apis import CompletionAPIData, RequestLifecycleMetric
from inference_perf.apis.response_errors import InvalidResponseError
from inference_perf.client.modelserver.openai_client import (
    _extract_async_request_id,
    openAIModelServerClientSession,
)
from inference_perf.config import APIConfig, APIType, AsyncPollingConfig


class _MockHttpContext:
    # Build an async context manager returning a mock aiohttp response for the given status, body, and headers.
    def __init__(self, status: int, body: str, headers: Dict[str, str] | None = None, delay_sec: float = 0.0) -> None:
        self.delay_sec = delay_sec
        self.resp = MagicMock()
        self.resp.status = status
        self.resp.headers = headers or {}
        self.resp.text = AsyncMock(return_value=body)
        self.resp.read = AsyncMock(return_value=body.encode("utf-8"))
        self.resp.json = AsyncMock(side_effect=lambda: json.loads(body))

    # Return the mock response when entering `async with`, optionally sleeping first.
    async def __aenter__(self) -> MagicMock:
        if self.delay_sec > 0:
            await asyncio.sleep(self.delay_sec)
        return self.resp

    # Exit `async with` without suppressing exceptions.
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


# Construct a mock OpenAI model server client with the given APIConfig and timeout.
def _make_mock_client(api_config: APIConfig, timeout: float | None = 10.0) -> MagicMock:
    client = MagicMock()
    client.uri = "http://gateway:8081"
    client.model_name = "Qwen/Qwen3-0.6B"
    client.max_completion_tokens = 32
    client.ignore_eos = True
    client.api_key = "secret-key"
    client.api_config = api_config
    client.timeout = timeout
    client.cert_path = None
    client.key_path = None
    client.request_retries = 2
    client.request_retry_backoff_sec = 0.01
    client.otel = MagicMock()
    client.otel.enabled = False
    client.otel.trace_llm_request.return_value.__enter__.return_value = None
    client.otel.trace_llm_request.return_value.__exit__.return_value = None
    client.tokenizer = MagicMock()
    client.tokenizer.count_tokens.return_value = 8
    client.metrics_collector = MagicMock()
    return client


# Create a session with a mocked aiohttp.ClientSession, closing the initial real session cleanly.
async def _make_session(client: MagicMock) -> tuple[openAIModelServerClientSession, MagicMock]:
    session = openAIModelServerClientSession(client)
    await session.close()
    mock_http = MagicMock()
    session.session = mock_http
    return session, mock_http


# Validate AsyncPollingConfig defaults, relative-path requirement, and streaming incompatibility.
def test_async_polling_config_validation_and_defaults() -> None:
    defaults = AsyncPollingConfig()
    assert defaults.poll_url_template == "/v1/requests/{id}"
    assert defaults.id_json_field == "id"
    assert defaults.poll_interval_sec == 0.5

    with pytest.raises(ValueError, match="must contain '\\{id\\}'"):
        AsyncPollingConfig(poll_url_template="/v1/requests/static")

    with pytest.raises(ValueError, match="poll_url_template must start with '/'"):
        AsyncPollingConfig(poll_url_template="v1/requests/{id}")

    with pytest.raises(ValueError, match="poll_url_template must start with '/'"):
        AsyncPollingConfig(poll_url_template="https://other.host/v1/requests/{id}")

    with pytest.raises(ValueError, match="streaming is not supported when async_polling is configured"):
        APIConfig(
            type=APIType.Completion,
            streaming=True,
            async_polling=AsyncPollingConfig(),
        )


# Cover every branch of _extract_async_request_id: nested fields, non-dict intermediate, empty id, booleans, and invalid JSON.
def test_extract_async_request_id_variants() -> None:
    nested_cfg = AsyncPollingConfig(id_json_field="data.job_id")
    assert _extract_async_request_id(json.dumps({"data": {"job_id": "req-7"}}), nested_cfg) == "req-7"
    assert _extract_async_request_id(json.dumps({"data": {"job_id": 123}}), nested_cfg) == "123"
    # Non-dict intermediate node must not crash and returns None.
    assert _extract_async_request_id(json.dumps({"data": 5}), nested_cfg) is None
    # Boolean values must not be coerced via isinstance(True, int).
    assert _extract_async_request_id(json.dumps({"data": {"job_id": True}}), nested_cfg) is None
    # Empty-string JSON id returns None.
    flat_cfg = AsyncPollingConfig(id_json_field="id")
    assert _extract_async_request_id(json.dumps({"id": ""}), flat_cfg) is None
    # Neither JSON null nor a float is an id: null must not come back as the string "None".
    assert _extract_async_request_id(json.dumps({"id": None}), flat_cfg) is None
    assert _extract_async_request_id(json.dumps({"id": 1.5}), flat_cfg) is None
    # Empty body, malformed JSON, non-object JSON, and missing field all return None.
    assert _extract_async_request_id("   ", flat_cfg) is None
    assert _extract_async_request_id("not-json", nested_cfg) is None
    assert _extract_async_request_id("[1, 2, 3]", flat_cfg) is None
    assert _extract_async_request_id("{}", nested_cfg) is None


# Poll a 202 enqueue response until 200, preserving tenant/auth headers, omitting content-type, and skipping process_failure.
@pytest.mark.asyncio
async def test_enqueue_202_polls_until_200_and_preserves_tenant_header() -> None:
    api_cfg = APIConfig(
        type=APIType.Completion,
        streaming=False,
        headers={
            "x-llm-d-async-mode": "enqueue",
            "x-llm-d-tenant": "premium",
            "x-llm-d-request-timeout-seconds": "45",
        },
        async_polling=AsyncPollingConfig(
            poll_url_template="/v1/requests/{id}",
            poll_interval_sec=0.005,
        ),
    )
    client = _make_mock_client(api_cfg)
    session, mock_http = await _make_session(client)

    mock_http.post.return_value = _MockHttpContext(
        202,
        json.dumps({"id": "job/4217", "status": "pending"}),
    )

    completion_payload = json.dumps(
        {
            "id": "cmpl-4217",
            "choices": [{"text": "hello async world"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 6},
        }
    )
    get_calls: List[tuple[str, Dict[str, str], aiohttp.ClientTimeout | None]] = []

    # Return 202 on the first GET poll and 200 with a completion body on the second GET poll.
    def _fake_get(
        url: str,
        headers: Dict[str, str],
        timeout: aiohttp.ClientTimeout | None = None,
    ) -> _MockHttpContext:
        get_calls.append((url, dict(headers), timeout))
        if len(get_calls) == 1:
            return _MockHttpContext(202, json.dumps({"id": "job/4217", "status": "pending"}))
        return _MockHttpContext(200, completion_payload)

    mock_http.get.side_effect = _fake_get

    req = CompletionAPIData(prompt="Summarize async batching.", max_tokens=16)
    with patch.object(CompletionAPIData, "process_failure", new_callable=AsyncMock) as fail_spy:
        await session.process_request(req, stage_id=0, scheduled_time=0.0)
        fail_spy.assert_not_called()

    assert len(get_calls) == 2
    poll_url, poll_headers, poll_timeout = get_calls[0]
    assert poll_url == "http://gateway:8081/v1/requests/job%2F4217"
    assert poll_headers.get("x-llm-d-tenant") == "premium"
    assert poll_headers.get("Authorization") == "Bearer secret-key"
    assert "content-type" not in {k.lower() for k in poll_headers}
    assert isinstance(poll_timeout, aiohttp.ClientTimeout)

    client.metrics_collector.record_metric.assert_called_once()
    recorded: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    assert recorded.error is None
    assert recorded.info.request_metrics.text.input_tokens == 12
    assert recorded.info.response_metrics is not None


# Record a direct 200 POST response as a normal success without issuing any GET polls when async_polling is configured.
@pytest.mark.asyncio
async def test_async_polling_direct_200_succeeds_without_polling() -> None:
    api_cfg = APIConfig(
        type=APIType.Completion,
        streaming=False,
        async_polling=AsyncPollingConfig(poll_interval_sec=0.005),
    )
    client = _make_mock_client(api_cfg)
    session, mock_http = await _make_session(client)

    completion_payload = json.dumps(
        {
            "id": "cmpl-direct",
            "choices": [{"text": "immediate reply"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }
    )
    mock_http.post.return_value = _MockHttpContext(200, completion_payload)

    req = CompletionAPIData(prompt="Direct 200", max_tokens=8)
    await session.process_request(req, stage_id=0, scheduled_time=0.0)

    mock_http.get.assert_not_called()
    recorded: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    assert recorded.error is None
    assert recorded.info.request_metrics.text.input_tokens == 5


# Record a direct 503 POST response as HTTP Error 503 without issuing any GET polls when async_polling is configured.
@pytest.mark.asyncio
async def test_async_polling_direct_503_records_error_without_polling() -> None:
    api_cfg = APIConfig(
        type=APIType.Completion,
        streaming=False,
        async_polling=AsyncPollingConfig(poll_interval_sec=0.005),
    )
    client = _make_mock_client(api_cfg)
    session, mock_http = await _make_session(client)

    mock_http.post.return_value = _MockHttpContext(503, "service unavailable")

    req = CompletionAPIData(prompt="Direct 503", max_tokens=8)
    await session.process_request(req, stage_id=0, scheduled_time=0.0)

    mock_http.get.assert_not_called()
    recorded: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    assert recorded.error is not None
    assert recorded.error.error_type == "HTTP Error 503"


# Treat client.timeout == 0 (and None) as unbounded polling timeout, omitting per-GET timeout override.
@pytest.mark.asyncio
@pytest.mark.parametrize("client_timeout", [None, 0.0])
async def test_enqueue_202_unbounded_timeout_omits_poll_timeout(client_timeout: float | None) -> None:
    api_cfg = APIConfig(
        type=APIType.Completion,
        streaming=False,
        async_polling=AsyncPollingConfig(poll_interval_sec=0.005),
    )
    client = _make_mock_client(api_cfg, timeout=client_timeout)
    session, mock_http = await _make_session(client)

    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-unbounded"}))
    completion_payload = json.dumps(
        {
            "id": "cmpl-unbounded",
            "choices": [{"text": "done"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }
    )
    get_timeouts: List[aiohttp.ClientTimeout | None] = []

    # Record whether a timeout kwarg was passed and return a 200 completion.
    def _fake_get(
        url: str,
        headers: Dict[str, str],
        timeout: aiohttp.ClientTimeout | None = None,
    ) -> _MockHttpContext:
        get_timeouts.append(timeout)
        return _MockHttpContext(200, completion_payload)

    mock_http.get.side_effect = _fake_get

    req = CompletionAPIData(prompt="No timeout", max_tokens=8)
    await session.process_request(req, stage_id=0, scheduled_time=0.0)

    assert get_timeouts == [None]
    recorded: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    assert recorded.error is None


# Poll once more at the deadline when remaining <= poll_interval_sec so a job finishing in the last interval succeeds.
@pytest.mark.asyncio
async def test_enqueue_202_final_poll_at_deadline_catches_late_200() -> None:
    api_cfg = APIConfig(
        type=APIType.Completion,
        streaming=False,
        async_polling=AsyncPollingConfig(poll_interval_sec=0.03),
    )
    client = _make_mock_client(api_cfg, timeout=0.05)
    session, mock_http = await _make_session(client)

    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-late-ok"}))
    completion_payload = json.dumps(
        {
            "id": "cmpl-late-ok",
            "choices": [{"text": "finished in last interval"}],
            "usage": {"prompt_tokens": 6, "completion_tokens": 4},
        }
    )
    poll_count = 0

    # Return 202 on the first poll (~30ms) and 200 on the final deadline poll (~50ms).
    def _fake_get(
        url: str,
        headers: Dict[str, str],
        timeout: aiohttp.ClientTimeout | None = None,
    ) -> _MockHttpContext:
        nonlocal poll_count
        poll_count += 1
        assert timeout is not None and timeout.total is not None and timeout.total > 0
        if poll_count == 1:
            return _MockHttpContext(202, json.dumps({"id": "job-late-ok", "status": "pending"}))
        return _MockHttpContext(200, completion_payload)

    mock_http.get.side_effect = _fake_get

    req = CompletionAPIData(prompt="Late success", max_tokens=8)
    await session.process_request(req, stage_id=0, scheduled_time=0.0)

    assert poll_count == 2
    recorded: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    assert recorded.error is None


# A clock that moves only when the client sleeps, each time by the requested seconds plus drift_sec.
class _DriftingClock:
    def __init__(self, drift_sec: float) -> None:
        self.now = 0.0
        self.drift_sec = drift_sec

    # Stand in for time.perf_counter.
    def perf_counter(self) -> float:
        return self.now

    # Stand in for asyncio.sleep.
    async def sleep(self, seconds: float) -> None:
        self.now += seconds + self.drift_sec


# Send one request that gets a 202 and poll it on a _DriftingClock, with every GET answered by poll_response.
# Returns the timeout of each GET in seconds, and the recorded metric.
async def _poll_with_drift(
    monkeypatch: pytest.MonkeyPatch,
    poll_interval_sec: float,
    request_timeout: float,
    drift_sec: float,
    poll_response: _MockHttpContext,
) -> tuple[List[float], RequestLifecycleMetric]:
    api_cfg = APIConfig(type=APIType.Completion, async_polling=AsyncPollingConfig(poll_interval_sec=poll_interval_sec))
    client = _make_mock_client(api_cfg, timeout=request_timeout)
    session, mock_http = await _make_session(client)
    clock = _DriftingClock(drift_sec)
    monkeypatch.setattr("inference_perf.client.modelserver.openai_client.sleep", clock.sleep)
    monkeypatch.setattr("inference_perf.client.modelserver.openai_client.time.perf_counter", clock.perf_counter)
    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-deadline"}))
    mock_http.get.return_value = poll_response

    await session.process_request(CompletionAPIData(prompt="At the deadline", max_tokens=8), stage_id=0, scheduled_time=0.0)

    timeouts = [call.kwargs["timeout"].total for call in mock_http.get.call_args_list]
    recorded: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    return timeouts, recorded


# One GET goes out after the first sleep, wherever that sleep ends, and its 200 is a success. Its timeout is the time
# left, but at least the poll interval, capped at 1s.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "poll_interval_sec, request_timeout, drift_sec, get_timeout",
    [
        pytest.param(0.5, 10.0, 0.0, 9.5, id="9.5s left"),
        pytest.param(0.5, 0.8, 0.4, 0.5, id="0.1s after the deadline"),
        pytest.param(0.5, 0.4, -0.0001, 0.5, id="0.1ms left on the last poll"),
        pytest.param(0.5, 0.5001, 0.0, 0.5, id="0.1ms left on an earlier poll"),
        pytest.param(5.0, 4.0, 0.0, 1.0, id="no time left and a 5s interval"),
    ],
)
async def test_enqueue_202_poll_gets_time_to_answer(
    monkeypatch: pytest.MonkeyPatch, poll_interval_sec: float, request_timeout: float, drift_sec: float, get_timeout: float
) -> None:
    done = json.dumps({"id": "cmpl-deadline", "choices": [{"text": "done"}], "usage": {"completion_tokens": 1}})
    response = _MockHttpContext(200, done)
    timeouts, recorded = await _poll_with_drift(monkeypatch, poll_interval_sec, request_timeout, drift_sec, response)
    assert timeouts == [get_timeout]
    assert recorded.error is None


# A sleep that ends 0.1s after the deadline, with the job still pending -> one GET, then TimeoutError.
@pytest.mark.asyncio
async def test_enqueue_202_still_pending_after_the_deadline_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    pending = json.dumps({"id": "job-deadline", "status": "pending"})
    timeouts, recorded = await _poll_with_drift(monkeypatch, 0.5, 0.8, 0.4, _MockHttpContext(202, pending))
    assert timeouts == [0.5]
    assert recorded.error is not None
    assert recorded.error.error_type == "TimeoutError"


# Record InvalidEnqueueResponse without polling when a 202 response body contains no request ID.
@pytest.mark.asyncio
async def test_enqueue_202_missing_request_id_records_invalid_enqueue_response() -> None:
    api_cfg = APIConfig(
        type=APIType.Completion,
        streaming=False,
        async_polling=AsyncPollingConfig(poll_interval_sec=0.005),
    )
    client = _make_mock_client(api_cfg)
    session, mock_http = await _make_session(client)

    mock_http.post.return_value = _MockHttpContext(202, "{}")

    req = CompletionAPIData(prompt="No ID", max_tokens=8)
    await session.process_request(req, stage_id=0, scheduled_time=0.0)

    mock_http.get.assert_not_called()
    recorded: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    assert recorded.error is not None
    assert recorded.error.error_type == "InvalidEnqueueResponse"


# Record HTTP Error 504 without retrying POST when a polled job terminates with 504 DEADLINE_EXCEEDED.
@pytest.mark.asyncio
async def test_enqueue_202_terminal_504_deadline_exceeded_is_not_retried() -> None:
    api_cfg = APIConfig(
        type=APIConfig.model_fields["type"].default,
        streaming=False,
        headers={
            "x-llm-d-async-mode": "enqueue",
            "x-llm-d-tenant": "batch",
            "x-llm-d-request-timeout-seconds": "10",
        },
        async_polling=AsyncPollingConfig(poll_interval_sec=0.005),
    )
    client = _make_mock_client(api_cfg)
    session, mock_http = await _make_session(client)

    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-expired-99"}))
    mock_http.get.return_value = _MockHttpContext(
        504,
        json.dumps({"error": {"code": "DEADLINE_EXCEEDED", "message": "deadline exceeded"}}),
    )

    req = CompletionAPIData(prompt="Late job", max_tokens=16)
    await session.process_request(req, stage_id=0, scheduled_time=0.0)

    # POST was accepted (202), so transport retry loop must not re-POST a duplicate job.
    assert mock_http.post.call_count == 1
    recorded: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    assert recorded.error is not None
    assert recorded.error.error_type == "HTTP Error 504"


# Record InBandError and keep raw body when a 200 poll response carries an in-band error payload.
@pytest.mark.asyncio
async def test_enqueue_202_invalid_200_poll_body_records_in_band_error() -> None:
    api_cfg = APIConfig(
        type=APIType.Completion,
        streaming=False,
        async_polling=AsyncPollingConfig(poll_interval_sec=0.005),
    )
    client = _make_mock_client(api_cfg)
    session, mock_http = await _make_session(client)

    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-bad-200"}))
    bad_body = json.dumps({"error": {"message": "upstream failure inside 200"}})
    mock_http.get.return_value = _MockHttpContext(200, bad_body)

    req = CompletionAPIData(prompt="Bad 200 body", max_tokens=16)
    await session.process_request(req, stage_id=0, scheduled_time=0.0)

    assert mock_http.post.call_count == 1
    recorded: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    assert recorded.error is not None
    assert recorded.error.error_type == "InBandError"
    assert recorded.response_data == bad_body


# Preserve InvalidResponseError.raw_content when process_response raises InvalidResponseError on a 200 poll.
@pytest.mark.asyncio
async def test_enqueue_202_invalid_response_error_preserves_raw_content() -> None:
    api_cfg = APIConfig(
        type=APIType.Completion,
        streaming=False,
        async_polling=AsyncPollingConfig(poll_interval_sec=0.005),
    )
    client = _make_mock_client(api_cfg)
    session, mock_http = await _make_session(client)

    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-raw-200"}))
    mock_http.get.return_value = _MockHttpContext(200, "{}")

    req = CompletionAPIData(prompt="Raw content error", max_tokens=16)
    with patch.object(
        CompletionAPIData,
        "process_response",
        new_callable=AsyncMock,
        side_effect=InvalidResponseError("missing choices", raw_content="raw-server-bytes"),
    ):
        await session.process_request(req, stage_id=0, scheduled_time=0.0)

    recorded: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    assert recorded.error is not None
    assert recorded.error.error_type == "InvalidResponseError"
    assert recorded.response_data == "raw-server-bytes"


# Record JSONDecodeError and retain the original poll_body when a non-InvalidResponseError is raised on a 200 poll.
@pytest.mark.asyncio
async def test_enqueue_202_non_invalid_response_error_keeps_poll_body() -> None:
    api_cfg = APIConfig(
        type=APIType.Completion,
        streaming=False,
        async_polling=AsyncPollingConfig(poll_interval_sec=0.005),
    )
    client = _make_mock_client(api_cfg)
    session, mock_http = await _make_session(client)

    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-non-json"}))
    mock_http.get.return_value = _MockHttpContext(200, "not-json-body")

    req = CompletionAPIData(prompt="Non-JSON 200", max_tokens=16)
    await session.process_request(req, stage_id=0, scheduled_time=0.0)

    recorded: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    assert recorded.error is not None
    assert recorded.error.error_type == "JSONDecodeError"
    assert recorded.response_data == "not-json-body"


# Record TimeoutError without retrying POST when the final deadline poll still returns 202.
@pytest.mark.asyncio
async def test_enqueue_202_poll_timeout_records_timeout_error() -> None:
    api_cfg = APIConfig(
        type=APIType.Completion,
        streaming=False,
        async_polling=AsyncPollingConfig(poll_interval_sec=0.01),
    )
    client = _make_mock_client(api_cfg, timeout=0.025)
    session, mock_http = await _make_session(client)

    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-stuck"}))
    mock_http.get.return_value = _MockHttpContext(202, json.dumps({"id": "job-stuck", "status": "pending"}))

    req = CompletionAPIData(prompt="Stuck job", max_tokens=16)
    await session.process_request(req, stage_id=0, scheduled_time=0.0)

    assert mock_http.post.call_count == 1
    assert mock_http.get.call_count >= 2
    recorded: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    assert recorded.error is not None
    assert recorded.error.error_type == "TimeoutError"


# Record TimeoutError immediately before polling if the 202 enqueue itself exhausted load.request_timeout.
@pytest.mark.asyncio
async def test_enqueue_202_deadline_already_expired_skips_poll() -> None:
    api_cfg = APIConfig(
        type=APIType.Completion,
        streaming=False,
        async_polling=AsyncPollingConfig(poll_interval_sec=0.01),
    )
    client = _make_mock_client(api_cfg, timeout=0.02)
    session, mock_http = await _make_session(client)

    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-slow-post"}), delay_sec=0.04)

    req = CompletionAPIData(prompt="Slow enqueue", max_tokens=16)
    await session.process_request(req, stage_id=0, scheduled_time=0.0)

    mock_http.get.assert_not_called()
    recorded: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    assert recorded.error is not None
    assert recorded.error.error_type == "TimeoutError"


# Record StageTeardownCancelled and re-raise CancelledError if stage teardown cancels an active poll.
@pytest.mark.asyncio
async def test_enqueue_202_cancelled_during_poll_records_cancelled_and_reraises() -> None:
    api_cfg = APIConfig(
        type=APIType.Completion,
        streaming=False,
        async_polling=AsyncPollingConfig(poll_interval_sec=5.0),
    )
    client = _make_mock_client(api_cfg, timeout=30.0)
    session, mock_http = await _make_session(client)

    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-cancel"}))

    req = CompletionAPIData(prompt="Cancel while polling", max_tokens=16)
    task = asyncio.create_task(session.process_request(req, stage_id=0, scheduled_time=0.0))
    await asyncio.sleep(0.01)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    recorded: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    assert recorded.error is not None
    assert recorded.error.error_type == "StageTeardownCancelled"


# Treat HTTP 202 as HTTP Error 202 when api.async_polling is not configured (backwards compatibility).
@pytest.mark.asyncio
async def test_http_202_without_async_polling_records_http_error_202() -> None:
    api_cfg = APIConfig(type=APIType.Completion, streaming=False)
    client = _make_mock_client(api_cfg)
    session, mock_http = await _make_session(client)

    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-ignored"}))

    req = CompletionAPIData(prompt="Unexpected 202", max_tokens=8)
    await session.process_request(req, stage_id=0, scheduled_time=0.0)

    mock_http.get.assert_not_called()
    recorded: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    assert recorded.error is not None
    assert recorded.error.error_type == "HTTP Error 202"


# --- server_request_id under async polling (#685) ---

COMPLETION_WITHOUT_ID = json.dumps({"choices": [{"text": "done"}], "usage": {"prompt_tokens": 4, "completion_tokens": 1}})


# A completion API config that polls every 5 ms, with the given job ID field.
def _polling_config(id_json_field: str = "id") -> APIConfig:
    return APIConfig(
        type=APIType.Completion,
        streaming=False,
        async_polling=AsyncPollingConfig(id_json_field=id_json_field, poll_interval_sec=0.005),
    )


# Sends one completion request through the session and returns its recorded metric.
async def _send(session: openAIModelServerClientSession, client: MagicMock) -> RequestLifecycleMetric:
    await session.process_request(CompletionAPIData(prompt="p", max_tokens=8), stage_id=0, scheduled_time=0.0)
    metric: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    return metric


# Enqueued as "job-1"; the final poll returns a completion with id "cmpl-9". Expects
# server_request_id "cmpl-9", and the poll carrying the same x-request-id as the request_id.
@pytest.mark.asyncio
async def test_server_request_id_from_the_final_poll() -> None:
    client = _make_mock_client(_polling_config())
    session, mock_http = await _make_session(client)
    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-1"}))
    completion = json.dumps(
        {"id": "cmpl-9", "choices": [{"text": "done"}], "usage": {"prompt_tokens": 4, "completion_tokens": 1}}
    )
    mock_http.get.return_value = _MockHttpContext(200, completion)

    metric = await _send(session, client)

    assert metric.error is None
    assert metric.server_request_id == "cmpl-9"
    assert metric.request_id is not None
    assert mock_http.get.call_args.kwargs["headers"]["x-request-id"] == metric.request_id


# Enqueued as "job-1"; the final poll returns a completion without an id and header
# x-request-id "srv-poll". Expects server_request_id "job-1".
@pytest.mark.asyncio
async def test_server_request_id_falls_back_to_the_enqueued_job() -> None:
    client = _make_mock_client(_polling_config())
    session, mock_http = await _make_session(client)
    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-1"}))
    mock_http.get.return_value = _MockHttpContext(200, COMPLETION_WITHOUT_ID, {"x-request-id": "srv-poll"})

    metric = await _send(session, client)

    assert metric.error is None
    assert metric.server_request_id == "job-1"


# With id_json_field "job.request_id", enqueued as {"job": {"request_id": "job-7"}}; the final
# poll has no id. Expects server_request_id "job-7".
@pytest.mark.asyncio
async def test_server_request_id_falls_back_to_a_nested_job_id() -> None:
    client = _make_mock_client(_polling_config("job.request_id"))
    session, mock_http = await _make_session(client)
    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"job": {"request_id": "job-7"}}))
    mock_http.get.return_value = _MockHttpContext(200, COMPLETION_WITHOUT_ID)

    metric = await _send(session, client)

    assert metric.server_request_id == "job-7"


# Enqueued as "job-stuck" with 202 header x-request-id "srv-202"; every poll returns 202 until
# the 25 ms deadline. Expects a TimeoutError with server_request_id "job-stuck".
@pytest.mark.asyncio
async def test_server_request_id_is_the_job_when_polling_times_out() -> None:
    client = _make_mock_client(_polling_config(), timeout=0.025)
    session, mock_http = await _make_session(client)
    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-stuck"}), {"x-request-id": "srv-202"})
    mock_http.get.return_value = _MockHttpContext(202, json.dumps({"id": "job-stuck", "status": "pending"}))

    metric = await _send(session, client)

    assert metric.error is not None
    assert metric.error.error_type == "TimeoutError"
    assert metric.server_request_id == "job-stuck"


# Enqueued as "job-1"; the poll's connection is refused. Expects a ClientConnectionError
# failure with server_request_id "job-1".
@pytest.mark.asyncio
async def test_server_request_id_is_the_job_when_a_poll_fails() -> None:
    client = _make_mock_client(_polling_config())
    session, mock_http = await _make_session(client)
    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-1"}))
    mock_http.get.side_effect = aiohttp.ClientConnectionError("refused")

    metric = await _send(session, client)

    assert metric.error is not None
    assert metric.error.error_type == "ClientConnectionError"
    assert metric.server_request_id == "job-1"


# With id_json_field "job.request_id", enqueued as {"id": "envelope-1", "job": {"request_id": "job-7"}};
# the poll's connection is refused. Expects server_request_id "job-7".
@pytest.mark.asyncio
async def test_server_request_id_is_not_read_from_the_202_body_when_a_poll_fails() -> None:
    client = _make_mock_client(_polling_config("job.request_id"))
    session, mock_http = await _make_session(client)
    enqueue_body = json.dumps({"id": "envelope-1", "job": {"request_id": "job-7"}})
    mock_http.post.return_value = _MockHttpContext(202, enqueue_body)
    mock_http.get.side_effect = aiohttp.ClientConnectionError("refused")

    metric = await _send(session, client)

    assert metric.error is not None
    assert metric.server_request_id == "job-7"


# Enqueued with job id " job-1 " or "   " and 202 header x-request-id "srv-202"; the poll's connection
# is refused. Expects server_request_id " job-1 ", or "srv-202" for a job id of only spaces.
@pytest.mark.asyncio
@pytest.mark.parametrize("job_id, expected", [(" job-1 ", " job-1 "), ("   ", "srv-202")])
async def test_server_request_id_blank_job_id_is_skipped(job_id: str, expected: str) -> None:
    client = _make_mock_client(_polling_config())
    session, mock_http = await _make_session(client)
    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": job_id}), {"x-request-id": "srv-202"})
    mock_http.get.side_effect = aiohttp.ClientConnectionError("refused")

    metric = await _send(session, client)

    assert metric.error is not None
    assert metric.server_request_id == expected


# Enqueued with job id "   "; the final poll returns a completion without an id and header x-request-id
# "srv-poll". Expects server_request_id "srv-poll".
@pytest.mark.asyncio
async def test_server_request_id_from_the_final_poll_header_when_the_job_id_is_blank() -> None:
    client = _make_mock_client(_polling_config())
    session, mock_http = await _make_session(client)
    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "   "}), {"x-request-id": "srv-202"})
    mock_http.get.return_value = _MockHttpContext(200, COMPLETION_WITHOUT_ID, {"x-request-id": "srv-poll"})

    metric = await _send(session, client)

    assert metric.error is None
    assert metric.server_request_id == "srv-poll"


# Enqueued as "job-cancel"; stage teardown cancels the request while it waits to poll.
# Expects StageTeardownCancelled with server_request_id "job-cancel".
@pytest.mark.asyncio
async def test_server_request_id_is_the_job_when_polling_is_cancelled() -> None:
    api_cfg = APIConfig(
        type=APIType.Completion,
        streaming=False,
        async_polling=AsyncPollingConfig(poll_interval_sec=5.0),
    )
    client = _make_mock_client(api_cfg, timeout=30.0)
    session, mock_http = await _make_session(client)
    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-cancel"}))

    task = asyncio.create_task(session.process_request(CompletionAPIData(prompt="p", max_tokens=8), 0, 0.0))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    metric: RequestLifecycleMetric = client.metrics_collector.record_metric.call_args.args[0]
    assert metric.error is not None
    assert metric.error.error_type == "StageTeardownCancelled"
    assert metric.server_request_id == "job-cancel"


# A 202 whose body {} names no job, with header x-request-id "srv-202". Expects an
# InvalidEnqueueResponse failure with server_request_id "srv-202".
@pytest.mark.asyncio
async def test_server_request_id_from_the_202_header_when_no_job_is_named() -> None:
    client = _make_mock_client(_polling_config())
    session, mock_http = await _make_session(client)
    mock_http.post.return_value = _MockHttpContext(202, "{}", {"x-request-id": "srv-202"})

    metric = await _send(session, client)

    mock_http.get.assert_not_called()
    assert metric.error is not None
    assert metric.error.error_type == "InvalidEnqueueResponse"
    assert metric.server_request_id == "srv-202"


# Enqueued as "job-1"; the final poll answers HTTP 500 with body {"id": "err-p"}, or with
# {"error": "boom"}. Expects an HTTP Error 500 with server_request_id "err-p", or "job-1".
@pytest.mark.asyncio
@pytest.mark.parametrize("body, expected", [('{"id": "err-p"}', "err-p"), ('{"error": "boom"}', "job-1")])
async def test_server_request_id_when_the_final_poll_is_an_http_error(body: str, expected: str) -> None:
    client = _make_mock_client(_polling_config())
    session, mock_http = await _make_session(client)
    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-1"}))
    mock_http.get.return_value = _MockHttpContext(500, body)

    metric = await _send(session, client)

    assert metric.error is not None
    assert metric.error.error_type == "HTTP Error 500"
    assert metric.server_request_id == expected


# Enqueued as "job-1"; the final poll is a 200 whose body {"id": "cmpl-x", "error": {...}} is an
# in-band error. Expects InBandError with server_request_id "cmpl-x".
@pytest.mark.asyncio
async def test_server_request_id_when_the_final_poll_is_an_in_band_error() -> None:
    client = _make_mock_client(_polling_config())
    session, mock_http = await _make_session(client)
    mock_http.post.return_value = _MockHttpContext(202, json.dumps({"id": "job-1"}))
    mock_http.get.return_value = _MockHttpContext(200, json.dumps({"id": "cmpl-x", "error": {"message": "boom"}}))

    metric = await _send(session, client)

    assert metric.error is not None
    assert metric.error.error_type == "InBandError"
    assert metric.server_request_id == "cmpl-x"
