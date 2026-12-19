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
"""Unit tests for TGI's native /generate and /generate_stream routes: the request body and the response parse."""

import json
from typing import AsyncGenerator, Dict, List, Mapping, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from inference_perf.apis import RequestLifecycleMetric, StreamedResponseMetrics, TGIGenerateAPIData, UnaryResponseMetrics
from inference_perf.apis.response_errors import EmptyResponseError, InBandError
from inference_perf.apis.tgi_generate import finish_reason, server_usage
from inference_perf.config import APIConfig, APIType
from inference_perf.reportgen.base import compute_request_latency_metrics, correct_streamed_response_metrics

STREAMING = APIConfig(type=APIType.TGIGenerate, streaming=True)
UNARY = APIConfig(type=APIType.TGIGenerate, streaming=False)

# Five generated tokens as TGI's router reports them: " caf" then "é" split over two byte tokens (the
# first decodes to "" until the character is complete), " au", and the EOS, which is special.
TOKENS = [
    {"id": 8073, "text": " caf", "logprob": -1.25, "special": False},
    {"id": 195, "text": "", "logprob": -0.5, "special": False},
    {"id": 169, "text": "é", "logprob": -0.01, "special": False},
    {"id": 1185, "text": " au", "logprob": -2.0, "special": False},
    {"id": 2, "text": "</s>", "logprob": -0.25, "special": True},
]
TEXT = " café au"


# /generate_stream's SSE body for `tokens`, one event per token and no [DONE]. TGI 3.3.7 (axum 0.7) writes
# `data: ` with a space; releases on axum 0.6 wrote `data:`. The last event carries generated_text and, unless
# `details` is None, details.
def _tgi_stream(tokens: List[Dict[str, object]], details: object, prefix: bytes = b"data: ") -> List[bytes]:
    events = []
    for i, token in enumerate(tokens):
        last = i == len(tokens) - 1
        event = {
            "index": i + 1,
            "token": token,
            "generated_text": TEXT if last else None,
            "details": details if last else None,
        }
        events.append(prefix + json.dumps(event).encode() + b"\n\n")
    return events


# The details of TOKENS' last event: stopped at the EOS after 5 tokens, 7 prompt tokens.
DETAILS = {"finish_reason": "eos_token", "generated_tokens": 5, "seed": None, "input_length": 7}


# A streamed response whose body arrives as `chunks`.
def _streamed(chunks: List[bytes]) -> MagicMock:
    async def iter_any() -> AsyncGenerator[bytes, None]:
        for chunk in chunks:
            yield chunk

    response = MagicMock()
    response.content.iter_any = iter_any
    return response


# A unary response whose JSON body is `body`, with `headers`.
def _unary(body: Mapping[str, object], headers: Optional[Dict[str, str]] = None) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=body)
    response.headers = headers or {}
    return response


# Counts whitespace-separated words, so "a b c" -> 3, with or without special tokens.
def _tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.count_tokens = lambda text, **kwargs: len(text.split())
    return tokenizer


# The type is tgi_generate. The route is /generate until a streamed body is built, then /generate_stream.
async def test_api_type_and_route() -> None:
    data = TGIGenerateAPIData(prompt="hi")
    assert data.get_api_type() == APIType.TGIGenerate
    assert data.get_route() == "/generate"

    await data.to_request_body("my-model", 16, ignore_eos=True, streaming=True)
    assert data.get_route() == "/generate_stream"

    await data.to_request_body("my-model", 16, ignore_eos=True, streaming=False)
    assert data.get_route() == "/generate"


# Prompt "hi", the client's 16 max tokens, ignore_eos -> inputs + parameters with details on. No model field
# and no ignore_eos: TGI has neither.
async def test_request_body_takes_the_clients_max_tokens() -> None:
    data = TGIGenerateAPIData(prompt="hi")

    body = await data.to_request_body("my-model", 16, ignore_eos=True, streaming=True)

    assert body == {"inputs": "hi", "parameters": {"max_new_tokens": 16, "details": True}}
    assert data.requested_max_tokens(body) == 16
    assert data.requested_ignore_eos(body) is None


# A request with its own 7 max tokens keeps them over the client's 16.
async def test_request_body_keeps_the_requests_own_max_tokens() -> None:
    body = await TGIGenerateAPIData(prompt="hi", max_tokens=7).to_request_body("my-model", 16, False, False)

    assert body["parameters"] == {"max_new_tokens": 7, "details": True}


# A body without parameters, or with a non-int or boolean max_new_tokens -> no requested max tokens.
@pytest.mark.parametrize(
    "payload",
    [{"inputs": "hi"}, {"parameters": "x"}, {"parameters": {"max_new_tokens": "7"}}, {"parameters": {"max_new_tokens": True}}],
)
def test_requested_max_tokens_without_an_int(payload: Mapping[str, object]) -> None:
    assert TGIGenerateAPIData(prompt="hi").requested_max_tokens(payload) is None


# Five token events, one an empty-text byte token and the last the special EOS, framed `data: ` (TGI 3.3.7) or
# `data:` (older releases) -> 5 token times, text " café au" without the EOS, its 2 words as the output length
# (counted as for completion), and the counts and stop reason from the last event's details.
@pytest.mark.parametrize("prefix", [b"data: ", b"data:"])
async def test_stream_counts_one_token_per_event(prefix: bytes) -> None:
    data = TGIGenerateAPIData(prompt="p")

    info = await data.process_response(_streamed(_tgi_stream(TOKENS, DETAILS, prefix)), STREAMING, _tokenizer())

    metrics = info.response_metrics
    assert isinstance(metrics, StreamedResponseMetrics)
    assert data.model_response == TEXT
    assert metrics.output_tokens == 2
    assert len(metrics.chunk_times) == 5
    assert metrics.output_token_times == metrics.chunk_times
    assert metrics.token_ids_returned is True
    assert metrics.server_usage == {"prompt_tokens": 7, "completion_tokens": 5}
    assert metrics.finish_reason == "eos_token"
    assert info.input_tokens == 7
    assert info.extra_info["raw_response"].startswith(prefix.decode() + "{")


# The same stream through the report: the 5 token times are kept and match details.generated_tokens, so no
# count mismatch, and TTFT and ITL come from the events. Re-tokenized, the text has 3 words for 5 tokens.
async def test_stream_feeds_the_reports_token_timeline() -> None:
    info = await TGIGenerateAPIData(prompt="p").process_response(
        _streamed(_tgi_stream(TOKENS, DETAILS)), STREAMING, _tokenizer()
    )
    metrics = info.response_metrics
    assert isinstance(metrics, StreamedResponseMetrics)
    token_times = list(metrics.output_token_times)
    start = token_times[0] - 0.5
    metric = RequestLifecycleMetric(
        request_data="{}", info=info, error=None, start_time=start, end_time=token_times[-1], scheduled_time=start
    )

    assert correct_streamed_response_metrics(metric, _tokenizer()) is False
    assert metrics.output_token_times == token_times
    latency = compute_request_latency_metrics(metric)
    assert latency["time_to_first_token"] == pytest.approx(0.5)
    assert len(latency["inter_token_latency_deltas"]) == 4


# A stream whose last event has no details (an older TGI, or a proxy that drops them) -> no usage and no stop
# reason; the prompt "x y z" counted client-side as 3, still 5 token times and the 2 words of text.
async def test_stream_without_details_counts_the_prompt_client_side() -> None:
    info = await TGIGenerateAPIData(prompt="x y z").process_response(
        _streamed(_tgi_stream(TOKENS, None)), STREAMING, _tokenizer()
    )

    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert info.response_metrics.server_usage is None
    assert info.response_metrics.finish_reason is None
    assert len(info.response_metrics.output_token_times) == 5
    assert info.response_metrics.output_tokens == 2
    assert info.input_tokens == 3


# A token without `text` (TGI always sends one; a proxy might not) -> still one token time, and no text.
async def test_stream_token_without_text_counts_and_adds_no_text() -> None:
    no_text: Dict[str, object] = {"id": 1185, "logprob": -2.0, "special": False}
    data = TGIGenerateAPIData(prompt="p")

    info = await data.process_response(
        _streamed(_tgi_stream([TOKENS[0], no_text, TOKENS[4]], DETAILS)), STREAMING, _tokenizer()
    )

    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert len(info.response_metrics.output_token_times) == 3
    assert data.model_response == " caf"


# A successful stream with an extra event that carries no token ({"index": 0}) -> not a token time.
async def test_stream_event_without_a_token_is_not_counted() -> None:
    chunks = _tgi_stream(TOKENS, DETAILS)
    info = await TGIGenerateAPIData(prompt="p").process_response(
        _streamed(chunks[:2] + [b'data: {"index": 0}\n\n'] + chunks[2:]), STREAMING, _tokenizer()
    )

    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert len(info.response_metrics.output_token_times) == 5


# A last event whose details is not an object ("x") -> no usage and no stop reason, and not a failure.
async def test_stream_details_that_are_not_an_object_give_no_usage() -> None:
    info = await TGIGenerateAPIData(prompt="x y z").process_response(
        _streamed(_tgi_stream(TOKENS, "x")), STREAMING, _tokenizer()
    )

    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert info.response_metrics.server_usage is None
    assert info.response_metrics.finish_reason is None
    assert len(info.response_metrics.output_token_times) == 5


# A stream with no token event (only a keep-alive comment) -> EmptyResponseError, not a zero-token success.
async def test_empty_stream_is_an_error() -> None:
    with pytest.raises(EmptyResponseError):
        await TGIGenerateAPIData(prompt="p").process_response(_streamed([b": keep-alive\n\n"]), STREAMING, _tokenizer())


# Two tokens, then the error event TGI streams when generation fails mid-request -> InBandError.
async def test_stream_error_event_is_an_error() -> None:
    error = (
        b'data: {"error":"Request failed during generation: Server error: CUDA out of memory","error_type":"generation"}\n\n'
    )
    with pytest.raises(InBandError, match="CUDA out of memory"):
        await TGIGenerateAPIData(prompt="p").process_response(
            _streamed(_tgi_stream(TOKENS[:2], None)[:2] + [error]), STREAMING, _tokenizer()
        )


# /generate's body for " Paris now" (2 tokens, stopped at max_new_tokens) and its x-prompt-tokens header of 7
# -> those counts as usage, the 2 words of text as the output length, finish reason "length".
async def test_unary_response() -> None:
    body = {
        "generated_text": " Paris now",
        "details": {
            "finish_reason": "length",
            "generated_tokens": 2,
            "seed": None,
            "prefill": [],
            "tokens": [
                {"id": 6233, "text": " Paris", "logprob": -0.12, "special": False},
                {"id": 1286, "text": " now", "logprob": -0.4, "special": False},
            ],
        },
    }
    data = TGIGenerateAPIData(prompt="p")

    info = await data.process_response(_unary(body, {"x-prompt-tokens": "7"}), UNARY, _tokenizer())

    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert data.model_response == " Paris now"
    assert info.response_metrics.output_tokens == 2
    assert info.response_metrics.server_usage == {"prompt_tokens": 7, "completion_tokens": 2}
    assert info.response_metrics.finish_reason == "length"
    assert info.input_tokens == 7


# A unary body that is only the EOS: empty text, 1 generated token, 4 prompt tokens -> a success with no visible
# output and the server's 1 completion token.
async def test_unary_response_of_only_the_eos() -> None:
    eos = {"id": 2, "text": "</s>", "logprob": -0.05, "special": True}
    body = {
        "generated_text": "",
        "details": {"finish_reason": "eos_token", "generated_tokens": 1, "seed": None, "prefill": [], "tokens": [eos]},
    }

    info = await TGIGenerateAPIData(prompt="p").process_response(_unary(body, {"x-prompt-tokens": "4"}), UNARY, _tokenizer())

    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 0
    assert info.response_metrics.server_usage == {"prompt_tokens": 4, "completion_tokens": 1}
    assert info.response_metrics.finish_reason == "eos_token"


# A unary body with "generated_text": null, details and the header -> a success with empty text, from the counts.
async def test_unary_response_with_null_text_and_counts() -> None:
    body = {"generated_text": None, "details": {"finish_reason": "length", "generated_tokens": 3}}
    data = TGIGenerateAPIData(prompt="p")

    info = await data.process_response(_unary(body, {"x-prompt-tokens": "4"}), UNARY, _tokenizer())

    assert data.model_response == ""
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 0
    assert info.response_metrics.server_usage == {"prompt_tokens": 4, "completion_tokens": 3}


# A unary body "a b" with no details and no x-prompt-tokens header -> prompt "x y z" counted client-side as 3
# and the 2 output words counted from the text, no usage.
async def test_unary_response_without_details_or_header() -> None:
    info = await TGIGenerateAPIData(prompt="x y z").process_response(_unary({"generated_text": "a b"}), UNARY, _tokenizer())

    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.server_usage is None
    assert info.response_metrics.output_tokens == 2
    assert info.input_tokens == 3


# An x-prompt-tokens header that is not a number -> ignored, the prompt "x y" counted client-side as 2.
async def test_unary_response_ignores_a_non_numeric_header() -> None:
    body = {"generated_text": "a", "details": {"finish_reason": "length", "generated_tokens": 1, "tokens": [TOKENS[0]]}}

    info = await TGIGenerateAPIData(prompt="x y").process_response(
        _unary(body, {"x-prompt-tokens": "n/a"}), UNARY, _tokenizer()
    )

    assert info.input_tokens == 2
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.server_usage == {"completion_tokens": 1}


# Unary bodies with neither text nor counts ({}, or a non-string text and details that are not an object)
# -> EmptyResponseError.
@pytest.mark.parametrize("body", [{}, {"generated_text": None, "details": "x"}])
async def test_unary_response_without_text_or_counts_is_an_error(body: Mapping[str, object]) -> None:
    with pytest.raises(EmptyResponseError):
        await TGIGenerateAPIData(prompt="p").process_response(_unary(body), UNARY, _tokenizer())


# A 200 whose unary body is TGI's error shape {"error": "...", "error_type": "..."} -> InBandError.
async def test_unary_error_payload_is_an_error() -> None:
    with pytest.raises(InBandError):
        await TGIGenerateAPIData(prompt="p").process_response(
            _unary({"error": "Input validation error", "error_type": "validation"}), UNARY, _tokenizer()
        )


# Each count alone, both, booleans or strings -> only the int counts under the OpenAI usage keys, or None.
@pytest.mark.parametrize(
    "prompt_tokens, completion_tokens, expected",
    [
        (7, 5, {"prompt_tokens": 7, "completion_tokens": 5}),
        (7, None, {"prompt_tokens": 7}),
        (None, 5, {"completion_tokens": 5}),
        (True, "5", None),
        (None, None, None),
    ],
)
def test_server_usage(prompt_tokens: object, completion_tokens: object, expected: object) -> None:
    assert server_usage(prompt_tokens, completion_tokens) == expected


# details with a stop reason -> it, verbatim; no details, no reason, an empty one or a non-string -> None.
@pytest.mark.parametrize(
    "details, expected",
    [
        ({"finish_reason": "stop_sequence"}, "stop_sequence"),
        (None, None),
        ({}, None),
        ({"finish_reason": ""}, None),
        ({"finish_reason": 1}, None),
    ],
)
def test_finish_reason(details: Optional[Mapping[str, object]], expected: Optional[str]) -> None:
    assert finish_reason(details) == expected


# A request sent for LoRA adapter "a", streamed or unary -> the result names adapter "a".
@pytest.mark.parametrize("config", [STREAMING, UNARY])
async def test_lora_adapter_is_recorded(config: APIConfig) -> None:
    response = (
        _streamed(_tgi_stream(TOKENS, DETAILS))
        if config.streaming
        else _unary({"generated_text": "a", "details": DETAILS}, {"x-prompt-tokens": "1"})
    )

    info = await TGIGenerateAPIData(prompt="p").process_response(response, config, _tokenizer(), lora_adapter="a")

    assert info.lora_adapter == "a"
