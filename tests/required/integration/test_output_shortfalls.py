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

"""Integration tests for issue #655 (#606 Integration tier, per-change lane).

A stream the server closes cleanly after a handful of tokens is a well-formed
200 with no stream break and no client/server token-count mismatch. Before
#655, neither ``finish_reason`` nor the requested ``max_tokens`` was captured,
so silent output shortfalls left no trace in the report.

These tests drive the real client against a fake server returning complete 200
responses with fewer tokens than ``max_tokens`` across OpenAI completion/chat,
Anthropic Messages, and SGLang ``/generate``, and assert:

- short 200 completions remain successes so measured throughput and latency stay
  intact;
- ``finish_reason``, ``max_tokens``, and wire-level ``ignore_eos`` are recorded
  on the request metric and per-request report;
- the summary reports ``finish_reasons``, ``output_shortfalls``, and
  ``ignore_eos_shortfalls``;
- ``validation.json`` emits a ``summary.output_shortfalls`` warning when
  shortfalls occurred on requests sent with ``ignore_eos: true``, and stays
  clean when ``ignore_eos`` was false or absent.

No model server needed.
"""

import json
from typing import List

import pytest

from fake_truncating_server import TruncatingSSEServer
from openai_client_harness import generate_report_files, run_request_against

from inference_perf.apis.anthropic_messages import AnthropicMessagesAPIData
from inference_perf.apis.chat import ChatCompletionAPIData, ChatMessage
from inference_perf.apis.completion import CompletionAPIData
from inference_perf.apis.sglang_generate import SGLangGenerateAPIData
from inference_perf.config import APIConfig, APIType

MAX_TOKENS = 16


# The SSE frames of a completion stream that stops after `words` content words
# with the given finish_reason, followed by a usage frame that reports
# `completion_tokens` (defaults to len(words)).
def short_completion_stream(words: List[str], finish_reason: str, completion_tokens: int | None = None) -> List[str]:
    frames = [json.dumps({"choices": [{"index": 0, "text": f"{w} ", "finish_reason": None}]}) for w in words[:-1]] + [
        json.dumps({"choices": [{"index": 0, "text": words[-1], "finish_reason": finish_reason}]})
    ]
    usage = {"prompt_tokens": 4, "completion_tokens": completion_tokens if completion_tokens is not None else len(words)}
    frames.append(json.dumps({"choices": [], "usage": usage}))
    frames.append("[DONE]")
    return frames


# A unary chat body whose single choice carries `content`, `finish_reason`, and
# a usage block reporting `completion_tokens`.
def unary_chat_body(content: str, finish_reason: str, completion_tokens: int) -> str:
    return json.dumps(
        {
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 4, "completion_tokens": completion_tokens, "total_tokens": 4 + completion_tokens},
        }
    )


# Streaming completion, ignore_eos on, max_tokens 16: the fake sends 3 words
# with finish_reason "stop" and usage completion_tokens 3. Stays a success
# (error None), records max_tokens 16, ignore_eos True, and finish_reason "stop",
# counts 1 shortfall and 1 ignore_eos shortfall in the summary, and emits a
# summary.output_shortfalls warning in validation.json.
@pytest.mark.asyncio
async def test_streaming_short_stop_under_ignore_eos_stays_success_and_warns() -> None:
    async with TruncatingSSEServer(short_completion_stream(["one", "two", "three"], "stop"), missing_bytes=0) as server:
        metric = await run_request_against(server.base_url, ignore_eos=True)

    assert metric.error is None
    assert metric.max_tokens == MAX_TOKENS
    assert metric.ignore_eos is True
    assert metric.info.response_metrics is not None
    assert metric.info.response_metrics.finish_reason == "stop"

    reports = await generate_report_files([metric])
    summary = reports["summary_lifecycle_metrics.json"].contents
    entries = reports["per_request_lifecycle_metrics.json"].contents
    validation = reports["validation.json"].contents

    assert summary["successes"]["count"] == 1
    assert summary["failures"]["count"] == 0
    assert summary["successes"]["finish_reasons"] == {"stop": 1}
    assert summary["successes"]["output_shortfalls"] == 1
    assert summary["successes"]["ignore_eos_shortfalls"] == 1
    assert entries[0]["max_tokens"] == MAX_TOKENS
    assert entries[0]["ignore_eos"] is True
    assert entries[0]["info"]["response_metrics"]["finish_reason"] == "stop"

    summary_validation = validation["reports"]["summary_lifecycle_metrics.json"]
    assert summary_validation["errors"] == []
    warnings = [w for w in summary_validation["warnings"] if w["check"] == "summary.output_shortfalls"]
    assert len(warnings) == 1
    assert "1 of 1" in warnings[0]["message"]
    assert "stop=1" in warnings[0]["message"]


# Same short stream, ignore_eos off: stays a success with output_shortfalls 1,
# ignore_eos_shortfalls 0, and zero validation warnings.
@pytest.mark.asyncio
async def test_streaming_short_stop_without_ignore_eos_does_not_warn() -> None:
    async with TruncatingSSEServer(short_completion_stream(["one", "two", "three"], "stop"), missing_bytes=0) as server:
        metric = await run_request_against(server.base_url, ignore_eos=False)

    assert metric.error is None
    assert metric.ignore_eos is False

    reports = await generate_report_files([metric])
    summary = reports["summary_lifecycle_metrics.json"].contents
    validation = reports["validation.json"].contents

    assert summary["successes"]["finish_reasons"] == {"stop": 1}
    assert summary["successes"]["output_shortfalls"] == 1
    assert summary["successes"]["ignore_eos_shortfalls"] == 0
    assert validation["reports"]["summary_lifecycle_metrics.json"]["warnings"] == []


# Streaming completion delivering the full budget (16 of 16, finish_reason
# "length") with ignore_eos on: 0 shortfalls, 0 ignore_eos shortfalls, clean
# validation.json.
@pytest.mark.asyncio
async def test_streaming_full_budget_under_ignore_eos_is_clean() -> None:
    words = [f"w{i}" for i in range(MAX_TOKENS)]
    async with TruncatingSSEServer(short_completion_stream(words, "length"), missing_bytes=0) as server:
        metric = await run_request_against(server.base_url, ignore_eos=True)

    assert metric.error is None
    assert metric.info.response_metrics is not None
    assert metric.info.response_metrics.finish_reason == "length"

    reports = await generate_report_files([metric])
    summary = reports["summary_lifecycle_metrics.json"].contents
    validation = reports["validation.json"].contents

    assert summary["successes"]["finish_reasons"] == {"length": 1}
    assert summary["successes"]["output_shortfalls"] == 0
    assert summary["successes"]["ignore_eos_shortfalls"] == 0
    assert validation["reports"]["summary_lifecycle_metrics.json"]["warnings"] == []


# Server returns finish_reason "length" with only 10 of 16 tokens (e.g. a
# max_model_len cap) under ignore_eos: stays a success, counts as an ignore_eos
# shortfall, and warns naming finish_reasons: length=1.
@pytest.mark.asyncio
async def test_streaming_capped_length_under_ignore_eos_warns() -> None:
    words = [f"w{i}" for i in range(10)]
    async with TruncatingSSEServer(short_completion_stream(words, "length"), missing_bytes=0) as server:
        metric = await run_request_against(server.base_url, ignore_eos=True)

    assert metric.error is None
    reports = await generate_report_files([metric])
    summary = reports["summary_lifecycle_metrics.json"].contents
    validation = reports["validation.json"].contents

    assert summary["successes"]["finish_reasons"] == {"length": 1}
    assert summary["successes"]["output_shortfalls"] == 1
    assert summary["successes"]["ignore_eos_shortfalls"] == 1
    warnings = validation["reports"]["summary_lifecycle_metrics.json"]["warnings"]
    assert any(w["check"] == "summary.output_shortfalls" and "length=1" in w["message"] for w in warnings)


# Server usage takes precedence over the client word count: 16 streamed words
# with usage completion_tokens 5 against max_tokens 16 counts as 1 shortfall.
@pytest.mark.asyncio
async def test_server_completion_tokens_take_precedence_over_client_count() -> None:
    words = [f"w{i}" for i in range(MAX_TOKENS)]
    async with TruncatingSSEServer(short_completion_stream(words, "stop", completion_tokens=5), missing_bytes=0) as server:
        metric = await run_request_against(server.base_url, ignore_eos=True)

    reports = await generate_report_files([metric])
    summary = reports["summary_lifecycle_metrics.json"].contents
    assert summary["successes"]["output_shortfalls"] == 1
    assert summary["successes"]["ignore_eos_shortfalls"] == 1


# Unary chat with 2 of 16 tokens and finish_reason "stop": stays a success under
# both ignore_eos settings; warns only when ignore_eos is True.
@pytest.mark.asyncio
async def test_unary_chat_short_stop_tracks_ignore_eos() -> None:
    api_config = APIConfig(type=APIType.Chat, streaming=False)
    body = unary_chat_body("Paris.", "stop", 2)

    def chat_request() -> ChatCompletionAPIData:
        return ChatCompletionAPIData(messages=[ChatMessage(role="user", content="capital of France?")], max_tokens=16)

    async with TruncatingSSEServer([], missing_bytes=0, body=body, content_type="application/json") as server:
        with_ignore_eos = await run_request_against(server.base_url, api_config, chat_request(), ignore_eos=True)
    async with TruncatingSSEServer([], missing_bytes=0, body=body, content_type="application/json") as server:
        without_ignore_eos = await run_request_against(server.base_url, api_config, chat_request(), ignore_eos=False)

    assert with_ignore_eos.error is None
    assert without_ignore_eos.error is None

    reports_on = await generate_report_files([with_ignore_eos])
    assert reports_on["summary_lifecycle_metrics.json"].contents["successes"]["ignore_eos_shortfalls"] == 1
    assert any(
        w["check"] == "summary.output_shortfalls"
        for w in reports_on["validation.json"].contents["reports"]["summary_lifecycle_metrics.json"]["warnings"]
    )

    reports_off = await generate_report_files([without_ignore_eos])
    assert reports_off["summary_lifecycle_metrics.json"].contents["successes"]["output_shortfalls"] == 1
    assert reports_off["summary_lifecycle_metrics.json"].contents["successes"]["ignore_eos_shortfalls"] == 0
    assert reports_off["validation.json"].contents["reports"]["summary_lifecycle_metrics.json"]["warnings"] == []


# Anthropic Messages bodies never carry ignore_eos even when client.ignore_eos
# is True: a short "end_turn" reply (2 of 16) records ignore_eos None, counts as
# output_shortfalls 1, ignore_eos_shortfalls 0, and emits no validation warning.
@pytest.mark.asyncio
async def test_anthropic_short_reply_never_triggers_ignore_eos_warning() -> None:
    api_config = APIConfig(type=APIType.AnthropicMessages, streaming=False)
    body = json.dumps(
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "Paris."}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 4, "output_tokens": 2},
        }
    )
    data = AnthropicMessagesAPIData(messages=[ChatMessage(role="user", content="capital of France?")], max_tokens=16)

    async with TruncatingSSEServer([], missing_bytes=0, body=body, content_type="application/json") as server:
        metric = await run_request_against(server.base_url, api_config, data, ignore_eos=True)

    assert metric.error is None
    assert metric.max_tokens == 16
    assert metric.ignore_eos is None
    assert metric.info.response_metrics is not None
    assert metric.info.response_metrics.finish_reason == "end_turn"

    reports = await generate_report_files([metric])
    summary = reports["summary_lifecycle_metrics.json"].contents
    entries = reports["per_request_lifecycle_metrics.json"].contents
    validation = reports["validation.json"].contents

    assert summary["successes"]["finish_reasons"] == {"end_turn": 1}
    assert summary["successes"]["output_shortfalls"] == 1
    assert summary["successes"]["ignore_eos_shortfalls"] == 0
    assert entries[0]["max_tokens"] == 16
    assert "ignore_eos" not in entries[0]
    assert validation["reports"]["summary_lifecycle_metrics.json"]["warnings"] == []


# SGLang native /generate nests max_new_tokens and ignore_eos inside
# sampling_params and reports meta_info.finish_reason.type. A 2-token stop
# against max_new_tokens 16 with ignore_eos True records max_tokens 16,
# ignore_eos True, finish_reason "stop", and triggers the validation warning.
@pytest.mark.asyncio
async def test_sglang_generate_short_stop_reads_sampling_params_and_meta_info() -> None:
    api_config = APIConfig(type=APIType.SGLangGenerate, streaming=True)
    frames = [
        json.dumps(
            {
                "text": "one",
                "output_ids": [1],
                "meta_info": {"prompt_tokens": 4, "completion_tokens": 1, "finish_reason": None},
            }
        ),
        json.dumps(
            {
                "text": "one two",
                "output_ids": [1, 2],
                "meta_info": {
                    "prompt_tokens": 4,
                    "completion_tokens": 2,
                    "finish_reason": {"type": "stop", "matched": 2},
                },
            }
        ),
        "[DONE]",
    ]
    data = SGLangGenerateAPIData(prompt="the quick brown fox", max_tokens=16)

    async with TruncatingSSEServer(frames, missing_bytes=0) as server:
        metric = await run_request_against(server.base_url, api_config, data, ignore_eos=True)

    assert metric.error is None
    assert metric.max_tokens == 16
    assert metric.ignore_eos is True
    assert metric.info.response_metrics is not None
    assert metric.info.response_metrics.finish_reason == "stop"

    reports = await generate_report_files([metric])
    summary = reports["summary_lifecycle_metrics.json"].contents
    validation = reports["validation.json"].contents

    assert summary["successes"]["finish_reasons"] == {"stop": 1}
    assert summary["successes"]["output_shortfalls"] == 1
    assert summary["successes"]["ignore_eos_shortfalls"] == 1
    assert any(
        w["check"] == "summary.output_shortfalls" for w in validation["reports"]["summary_lifecycle_metrics.json"]["warnings"]
    )


# A 200 with usage but an empty choices list leaves response_metrics None, so
# it has nothing to compare against max_tokens: 0 shortfalls and no warning.
@pytest.mark.asyncio
async def test_no_response_metrics_is_not_counted_as_a_shortfall() -> None:
    body = json.dumps({"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 0}})
    async with TruncatingSSEServer([], missing_bytes=0, body=body, content_type="application/json") as server:
        metric = await run_request_against(
            server.base_url,
            APIConfig(type=APIType.Completion, streaming=False),
            CompletionAPIData(prompt="hi", max_tokens=16),
            ignore_eos=True,
        )

    assert metric.error is None
    assert metric.info.response_metrics is None
    reports = await generate_report_files([metric])
    summary = reports["summary_lifecycle_metrics.json"].contents
    assert summary["successes"]["output_shortfalls"] == 0
    assert summary["successes"]["ignore_eos_shortfalls"] == 0
    assert summary["successes"]["finish_reasons"] == {}
    assert reports["validation.json"].contents["reports"]["summary_lifecycle_metrics.json"]["warnings"] == []
