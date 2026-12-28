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
"""A synchronous batch chat POST from request construction through lifecycle reporting."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from inference_perf.apis import ChatMessage, RequestLifecycleMetric, UnaryResponseMetrics, VLLMBatchChatAPIData
from inference_perf.client.modelserver.mock_client import MockModelServerClient
from inference_perf.client.modelserver.openai_client import openAIModelServerClientSession
from inference_perf.config import APIConfig, APIType, DataConfig, DataGenType, PerRequestFieldsConfig, VLLMBatchChatConfig
from inference_perf.datagen.synthetic.mock_datagen import MockDataGenerator
from inference_perf.reportgen.base import (
    build_per_request_lifecycle_entry,
    metric_from_per_request_entry,
    summarize,
    summarize_requests,
)


# Two independent conversations. The first has a system message so flattening the batch changes its shape.
def _batch() -> VLLMBatchChatAPIData:
    return VLLMBatchChatAPIData(
        conversations=[
            [ChatMessage(role="system", content="Be brief"), ChatMessage(role="user", content="First")],
            [ChatMessage(role="user", content="Second")],
        ],
        max_tokens=4,
    )


# Run the real unary client against one stubbed HTTP 200. Count words so joining two replies loses a token.
async def _send(body: object) -> RequestLifecycleMetric:
    client = MagicMock()
    client.api_config = APIConfig(type=APIType.VLLMBatchChat)
    client.uri = "http://test-uri"
    client.api_key = client.cert_path = client.timeout = None
    client.max_completion_tokens = 30
    client.ignore_eos = True
    client.request_retries = 0
    client.tokenizer.count_tokens = lambda text, add_special_tokens=True: len(text.split()) + int(add_special_tokens)
    response = MagicMock(status=200, headers={})
    response.text = AsyncMock(return_value=json.dumps(body))
    response.json = AsyncMock(return_value=body)
    transport = MagicMock()
    transport.post.return_value.__aenter__.return_value = response
    with patch("aiohttp.TCPConnector"), patch("aiohttp.ClientSession", return_value=transport):
        session = openAIModelServerClientSession(client)
        await session.process_request(_batch(), stage_id=1, scheduled_time=0.0, lora_adapter="adapter")

    transport.post.assert_called_once()
    assert transport.post.call_args.args[0] == "http://test-uri/v1/chat/completions/batch"
    assert json.loads(transport.post.call_args.kwargs["data"]) == {
        "model": "adapter",
        "messages": [
            [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "First"}],
            [{"role": "user", "content": "Second"}],
        ],
        "stream": False,
        "max_tokens": 4,
        "ignore_eos": True,
    }
    assert client.otel.trace_llm_request.call_args.kwargs["operation_name"] == "chat.completions.batch"
    client.metrics_collector.record_metric.assert_called_once()
    metric = client.metrics_collector.record_metric.call_args.args[0]
    assert isinstance(metric, RequestLifecycleMetric)
    assert metric.response_data is not None
    assert metric.response_data == json.dumps(body)
    if metric.error is None:
        trace = client.otel.record_response_metrics.call_args.kwargs["response_info"]
        assert json.loads(trace["input_messages"]) == json.loads(metric.request_data)["messages"]
        assert json.loads(trace["output_message"]) == json.loads(metric.response_data)["choices"]
    return metric


# The public summary omits sample counts. Expose each distribution's actual size to detect duplicate latencies
# even when every value in the distribution is identical.
def _summarize_with_count(items: list[float], percentiles: list[float]) -> dict[str, float] | None:
    result = summarize(items, percentiles)
    if result is not None:
        result["samples"] = len(items)
    return result


# Two reversed choices, one with reasoning. Preserve each index, count usage once and measure one two-second request.
async def test_two_completions_share_one_request_latency() -> None:
    usage = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    metric = await _send(
        {
            "choices": [
                {"index": 1, "message": {"content": "two words", "reasoning": "think"}, "finish_reason": "length"},
                {"index": 0, "message": {"content": "one"}, "finish_reason": "stop"},
            ],
            "usage": usage,
        }
    )
    assert metric.error is None
    assert metric.info.lora_adapter == "adapter"
    assert metric.max_tokens == 4
    assert metric.ignore_eos is True
    metric.start_time, metric.end_time = 0.0, 2.0
    entry = build_per_request_lifecycle_entry(metric, PerRequestFieldsConfig(computed_metrics=True, response=False))
    assert entry["max_tokens"] == 4
    assert entry["info"]["response_metrics"]["completions"] == [
        {"index": 0, "output_tokens": 1, "finish_reason": "stop"},
        {"index": 1, "output_tokens": 3, "finish_reason": "length"},
    ]
    assert entry["info"]["response_metrics"]["server_usage"] == usage
    assert entry["computed_metrics"]["request_latency"] == 2.0
    assert entry["computed_metrics"]["time_to_first_token"] is None
    assert entry["computed_metrics"]["time_per_output_token"] is None

    # Rebuilding from the lifecycle entry needs no raw response or second parsing of choices.
    restored = metric_from_per_request_entry(entry)
    assert restored.max_tokens == 4
    with patch("inference_perf.reportgen.base.summarize", _summarize_with_count):
        summary = summarize_requests([restored], [50], use_server_output_tokens=True)
    assert summary.load_summary["count"] == summary.successes["count"] == 1
    assert summary.successes["latency"]["request_latency"]["samples"] == 1
    assert summary.successes["latency"]["request_latency"]["median"] == 2.0
    assert summary.successes["completions"]["count"] == 2
    assert summary.successes["completions"]["output_len"]["samples"] == 2
    assert summary.successes["completions"]["output_len"]["mean"] == 2.0
    assert summary.successes["throughput"]["requests_per_sec"] == 0.5
    assert summary.successes["throughput"]["completions_per_sec"] == 1.0
    assert summary.successes["throughput"]["output_tokens_per_sec"] == 3.5
    assert summary.successes["prompt_tokens"]["total"] == 11
    assert summary.successes["output_tokens"]["total"] == 7
    assert summary.successes["output_len"]["mean"] == 4
    assert summary.successes["finish_reasons"] == {"length": 1, "stop": 1}
    # 7 is short of two budgets of 4, but only one HTTP request fell short.
    assert summary.successes["output_shortfalls"] == summary.successes["ignore_eos_shortfalls"] == 1


# Two replies deliver four tokens each. Rebuilding without raw payloads must keep the wire cap of four
# and compare the eight delivered tokens with a batch budget of eight exactly once.
async def test_batch_chat_meets_budget_after_report_round_trip() -> None:
    choices = [{"index": i, "message": {"content": "one two three four"}, "finish_reason": "length"} for i in range(2)]
    metric = await _send({"choices": choices, "usage": {"prompt_tokens": 11, "completion_tokens": 8}})
    entry = build_per_request_lifecycle_entry(metric, PerRequestFieldsConfig(request=False, response=False))
    restored = metric_from_per_request_entry(entry)
    assert restored.max_tokens == 4
    successes = summarize_requests([restored], []).successes
    assert successes["completions"]["count"] == 2
    assert successes["output_shortfalls"] == successes["ignore_eos_shortfalls"] == 0


# No usage: count four words plus three message starts, then one content and two reasoning tokens without a BOS.
async def test_batch_fallback_counts_each_conversation_separately() -> None:
    metric = await _send(
        {
            "choices": [
                {"index": 0, "message": {"content": "answer"}},
                {"index": 1, "message": {"content": None, "reasoning_content": "still thinking"}},
            ]
        }
    )
    assert metric.error is None
    assert metric.info.input_tokens == 7
    summary = summarize_requests([metric], [])
    assert summary.successes["output_tokens"]["total"] == 3
    assert summary.successes["client_fallback_requests"] == {"prompt": 1, "output": 1}
    assert summary.successes["finish_reasons"] == {}


# Invalid or absent prompt_tokens falls back to seven input tokens once for the batch.
# Preserve the raw response and server output usage even when both input keys need removing.
@pytest.mark.parametrize(
    "usage",
    [{"prompt_tokens": "11"}, {"prompt_tokens": -1}, {"input_tokens": 11}, {"prompt_tokens": True, "input_tokens": 11}],
)
async def test_unusable_prompt_usage_is_a_client_fallback(usage: dict[str, object]) -> None:
    choices = [{"index": i, "message": {"content": "ok"}} for i in range(2)]
    body = {"choices": choices, "usage": {**usage, "completion_tokens": 2}}
    raw = json.dumps(body)
    metric = await _send(body)

    assert metric.error is None
    assert metric.response_data == raw
    assert metric.info.input_tokens == 7
    successes = summarize_requests([metric], []).successes
    assert successes["client_fallback_requests"] == {"prompt": 1, "output": 0}
    assert successes["output_tokens"]["total"] == 2
    assert metric.info.response_metrics is not None
    assert metric.info.response_metrics.server_usage == {"completion_tokens": 2}


# A server count of zero is valid and takes precedence over the client's seven tokens.
async def test_zero_prompt_usage_is_a_server_count() -> None:
    choices = [{"index": i, "message": {"content": "ok"}} for i in range(2)]
    usage = {"prompt_tokens": 0, "completion_tokens": 2}
    metric = await _send({"choices": choices, "usage": usage})

    assert metric.error is None
    assert metric.info.input_tokens == 0
    assert metric.info.response_metrics is not None
    assert metric.info.response_metrics.server_usage == usage
    assert summarize_requests([metric], []).successes["client_fallback_requests"] == {"prompt": 0, "output": 0}


# Two empty replies with batch usage count twice. A zero-length timing window yields zero completions per second.
async def test_batch_chat_empty_text_with_usage() -> None:
    metric = await _send(
        {
            "choices": [{"index": i, "message": {"content": ""}, "finish_reason": "stop"} for i in range(2)],
            "usage": {"prompt_tokens": 10, "completion_tokens": 0},
        }
    )
    assert metric.error is None
    metric.end_time = metric.start_time
    summary = summarize_requests([metric], [])
    assert summary.successes["completions"]["count"] == 2
    assert summary.successes["finish_reasons"] == {"stop": 2}
    assert summary.successes["throughput"]["completions_per_sec"] == 0.0
    assert summary.successes["latency"]["normalized_time_per_output_token"] is None


# A normal reply plus null, empty or omitted content. Batch usage permits the empty reply
# to count as zero tokens. Without usage the whole POST fails, including the normal reply.
@pytest.mark.parametrize("message", [{"content": None}, {"content": ""}, {"role": "assistant"}, {}])
@pytest.mark.parametrize("usage", [{"prompt_tokens": 10, "completion_tokens": 2}, None])
async def test_empty_reply_in_mixed_batch(message: dict[str, object], usage: dict[str, int] | None) -> None:
    body: dict[str, object] = {
        "choices": [
            {"index": 0, "message": {"content": "ok"}, "finish_reason": "stop"},
            {"index": 1, "message": message, "finish_reason": "length"},
        ]
    }
    if usage is not None:
        body["usage"] = usage
    metric = await _send(body)
    with patch("inference_perf.reportgen.base.summarize", _summarize_with_count):
        summary = summarize_requests([metric], [])
    successes = summary.successes
    assert summary.load_summary["count"] == 1
    if usage is None:
        assert metric.error is not None and metric.error.error_type == "EmptyResponseError"
        assert summary.failures["count"] == 1
        assert successes["count"] == 0
        assert successes["latency"]["request_latency"] is None
        assert "completions" not in successes
        return

    assert metric.error is None
    metrics = metric.info.response_metrics
    assert isinstance(metrics, UnaryResponseMetrics)
    assert metrics.completions is not None
    assert [(result.index, result.output_tokens) for result in metrics.completions] == [(0, 1), (1, 0)]
    assert successes["count"] == 1
    assert successes["latency"]["request_latency"]["samples"] == 1
    assert successes["completions"]["count"] == 2
    assert successes["completions"]["output_len"]["min"] == 0.0
    assert successes["finish_reasons"] == {"stop": 1, "length": 1}
    assert successes["prompt_tokens"]["total"] == 10
    assert successes["output_tokens"]["total"] == 2


# Even with usage, a missing, duplicate, extra, out-of-range or non-integer index invalidates the whole POST.
@pytest.mark.parametrize("indices", [[], [0], [0, 0], [0, 1, 2], [-1, 0], [0, 2], [0, True], [0, "1"], [0, 1.0]])
async def test_bad_indices_are_one_failed_request(indices: list[object]) -> None:
    choices = [{"index": i, "message": {"content": "answer"}} for i in indices]
    metric = await _send({"choices": choices, "usage": {"completion_tokens": 2}})
    assert metric.error is not None
    assert metric.error.error_type in ("InvalidResponseError", "ValidationError")
    summary = summarize_requests([metric], [])
    assert summary.failures["count"] == 1
    assert summary.successes["count"] == 0
    assert summary.successes["latency"]["request_latency"] is None
    assert "completions" not in summary.successes


# Missing choices, index or message fail validation. An error inside HTTP 200 is an InBandError.
@pytest.mark.parametrize(
    ("body", "error_type"),
    [
        ({"usage": {"completion_tokens": 2}}, "ValidationError"),
        ({"choices": [{"message": {"content": "a"}}, {"index": 1, "message": {"content": "b"}}]}, "ValidationError"),
        ({"choices": [{"index": 0, "message": {"content": "a"}}, {"index": 1}]}, "ValidationError"),
        ({"error": {"message": "invalid input"}}, "InBandError"),
    ],
)
async def test_invalid_batch_response(body: object, error_type: str) -> None:
    metric = await _send(body)
    assert metric.error is not None
    assert metric.error.error_type == error_type


# A direct request builder cannot bypass the API config's non-streaming restriction.
async def test_request_rejects_streaming() -> None:
    with pytest.raises(ValueError, match="streaming"):
        await _batch().to_request_body("model", max_tokens=4, ignore_eos=True, streaming=True)


# Ordinary unary text responses keep the same lifecycle shape with no batch-only fields.
def test_single_response_omits_batch_metrics() -> None:
    assert "completions" not in UnaryResponseMetrics(output_tokens=3).model_dump()


# An empty batch or a conversation without messages cannot produce a valid POST.
@pytest.mark.parametrize("conversations", [[], [[]]])
def test_reject_empty_conversations(conversations: list[list[ChatMessage]]) -> None:
    with pytest.raises(ValidationError):
        VLLMBatchChatAPIData(conversations=conversations)


# Mock data and a zero-delay mock server generate two indexed completions by default, or the configured batch size.
@pytest.mark.parametrize(
    ("options", "size"),
    [(None, 2), (VLLMBatchChatConfig(batch_size=1), 1), (VLLMBatchChatConfig(batch_size=3), 3)],
)
async def test_mock_batch_chat(options: VLLMBatchChatConfig | None, size: int) -> None:
    api = APIConfig(type=APIType.VLLMBatchChat, vllm_batch_chat=options)
    data = next(MockDataGenerator(api, DataConfig(type=DataGenType.Mock), None).get_data())
    assert data.get_api_type() == APIType.VLLMBatchChat
    collector = MagicMock()
    client = MockModelServerClient(collector, api, mock_latency=0)
    await client.process_request(data, stage_id=0, scheduled_time=0.0)
    collector.record_metric.assert_called_once()
    metric = collector.record_metric.call_args.args[0]
    assert metric.error is None
    payload = json.loads(metric.request_data)
    assert payload["max_tokens"] == 3
    assert payload["messages"] == [[{"role": "user", "content": f"mock prompt 1-{i}"}] for i in range(size)]
    metrics = metric.info.response_metrics
    assert isinstance(metrics, UnaryResponseMetrics)
    assert metrics.completions is not None
    assert [result.index for result in metrics.completions] == list(range(size))
