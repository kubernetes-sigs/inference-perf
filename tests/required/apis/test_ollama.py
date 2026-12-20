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
"""Unit tests for Ollama's native /api/generate and /api/chat routes: request bodies, NDJSON streams and unary bodies."""

import json
from typing import AsyncGenerator, Dict, List, Mapping, Union
from unittest.mock import AsyncMock, MagicMock

import pytest

from inference_perf.apis import (
    ChatMessage,
    OllamaChatAPIData,
    OllamaGenerateAPIData,
    RequestLifecycleMetric,
    StreamedResponseMetrics,
    UnaryResponseMetrics,
)
from inference_perf.apis.ollama import finish_reason, output_text, parse_stream, reasoning_text, server_usage, stream_state
from inference_perf.apis.response_errors import EmptyResponseError, InBandError
from inference_perf.config import APIConfig, APIType
from inference_perf.reportgen.base import compute_request_latency_metrics, correct_streamed_response_metrics

TOKENS = [f" w{i}" for i in range(16)]
FINAL_TEXT = "".join(TOKENS)
OllamaData = Union[OllamaGenerateAPIData, OllamaChatAPIData]


ROUTES = ["generate", "chat"]


# A new /api/generate or /api/chat record with prompt "a b c" (3 words), so no two cases share one.
def _record(route: str) -> OllamaData:
    if route == "generate":
        return OllamaGenerateAPIData(prompt="a b c")
    return OllamaChatAPIData(messages=[ChatMessage(role="user", content="a b c")])


# The line Ollama streams for `text` on the record's route: {"response": text} or {"message": {...}}.
def _line(data: OllamaData, text: str, **extra: object) -> Dict[str, object]:
    if isinstance(data, OllamaGenerateAPIData):
        return {"model": "m", "response": text, "done": False, **extra}
    return {"model": "m", "message": {"role": "assistant", "content": text}, "done": False, **extra}


# TOKENS one per line, then the done line with 10 prompt and 16 completion tokens, as Ollama 0.12 streams them.
def _ollama_stream(data: OllamaData) -> List[Dict[str, object]]:
    done = _line(data, "", done=True, done_reason="length", prompt_eval_count=10, eval_count=16)
    return [_line(data, token) for token in TOKENS] + [done]


# The lines as newline-delimited JSON, one network chunk per line.
def _ndjson(lines: List[Dict[str, object]]) -> List[bytes]:
    return [json.dumps(line).encode() + b"\n" for line in lines]


# A streamed response whose body arrives as `chunks`.
def _streamed(chunks: List[bytes]) -> MagicMock:
    async def iter_any() -> AsyncGenerator[bytes, None]:
        for chunk in chunks:
            yield chunk

    response = MagicMock()
    response.content.iter_any = iter_any
    return response


# A unary response whose JSON body is `body`.
def _unary(body: object) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=body)
    return response


# Counts whitespace-separated words, so "a b c" -> 3, with or without special tokens.
def _tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.count_tokens = lambda text, **kwargs: len(text.split())
    return tokenizer


# The record's API config, streamed or not.
def _config(data: OllamaData, streaming: bool) -> APIConfig:
    return APIConfig(type=data.get_api_type(), streaming=streaming)


# /api/generate is ollama_generate, /api/chat is ollama_chat.
def test_api_types_and_routes() -> None:
    generate, chat = _record("generate"), _record("chat")

    assert (generate.get_api_type(), generate.get_route()) == (APIType.OllamaGenerate, "/api/generate")
    assert (chat.get_api_type(), chat.get_route()) == (APIType.OllamaChat, "/api/chat")


# Prompt "hi", model "my-model", the client's 16 max tokens, streaming -> model, raw prompt, stream, num_predict 16.
# ignore_eos is not sent: Ollama has no such option.
async def test_generate_request_body() -> None:
    body = await OllamaGenerateAPIData(prompt="hi").to_request_body("my-model", 16, ignore_eos=True, streaming=True)

    assert body == {"model": "my-model", "prompt": "hi", "raw": True, "stream": True, "options": {"num_predict": 16}}


# A system and a user message, not streaming -> the messages as role/content, "stream": false (Ollama's default is true).
async def test_chat_request_body() -> None:
    data = OllamaChatAPIData(messages=[ChatMessage(role="system", content="be brief"), ChatMessage(role="user", content="hi")])

    body = await data.to_request_body("my-model", 16, ignore_eos=False, streaming=False)

    assert body == {
        "model": "my-model",
        "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
        "stream": False,
        "options": {"num_predict": 16},
    }


# A request with its own 7 max tokens keeps them over the client's 16.
async def test_request_body_keeps_the_requests_own_max_tokens() -> None:
    body = await OllamaGenerateAPIData(prompt="hi", max_tokens=7).to_request_body("m", 16, False, False)

    assert body["options"] == {"num_predict": 7}


# A chat message whose content is an image part list -> ValueError: /api/chat is sent text only.
async def test_chat_rejects_non_text_content() -> None:
    data = OllamaChatAPIData(messages=[ChatMessage(role="user", content=[{"type": "image_url", "image_url": {"url": "x"}}])])

    with pytest.raises(ValueError, match="text messages only"):
        await data.to_request_body("m", 16, False, False)


# An assistant message with content None, then a user message "hi" -> the None content sent as "", not a ValueError.
async def test_chat_sends_none_content_as_empty_text() -> None:
    data = OllamaChatAPIData(messages=[ChatMessage(role="assistant", content=None), ChatMessage(role="user", content="hi")])

    body = await data.to_request_body("m", 16, False, False)

    assert body["messages"] == [{"role": "assistant", "content": ""}, {"role": "user", "content": "hi"}]


# 16 tokens one per line on each route -> the 16 tokens once over 16 content chunks, one token time each,
# and the done line's 10 prompt / 16 completion tokens as usage.
@pytest.mark.parametrize("route", ROUTES)
async def test_stream_yields_each_token_once_with_the_done_lines_counts(route: str) -> None:
    data = _record(route)
    info = await data.process_response(_streamed(_ndjson(_ollama_stream(data))), _config(data, True), _tokenizer())

    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert data.model_response == FINAL_TEXT
    assert info.response_metrics.output_tokens == 16
    assert len(info.response_metrics.chunk_times) == 16
    assert info.response_metrics.output_token_times == info.response_metrics.chunk_times
    assert info.response_metrics.server_usage == {"prompt_tokens": 10, "completion_tokens": 16}
    assert info.response_metrics.finish_reason == "length"
    assert info.request_metrics.text is not None and info.request_metrics.text.input_tokens == 10


# The whole stream in one network chunk, and the same stream split mid-line every 7 bytes with no newline
# after the done line -> the same 16 tokens and counts either way.
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("split", ["one-chunk", "every-7-bytes"])
async def test_stream_lines_are_found_across_network_chunks(route: str, split: str) -> None:
    data = _record(route)
    body = b"".join(_ndjson(_ollama_stream(data))).rstrip(b"\n")
    chunks = [body] if split == "one-chunk" else [body[i : i + 7] for i in range(0, len(body), 7)]

    info = await data.process_response(_streamed(chunks), _config(data, True), _tokenizer())

    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert data.model_response == FINAL_TEXT
    assert info.response_metrics.server_usage == {"prompt_tokens": 10, "completion_tokens": 16}


# 16 tokens on each route through the report's token timeline -> 16 token times, no client/server count
# mismatch with eval_count 16, and a TTFT.
@pytest.mark.parametrize("route", ROUTES)
async def test_stream_feeds_the_reports_token_timeline(route: str) -> None:
    data = _record(route)
    info = await data.process_response(_streamed(_ndjson(_ollama_stream(data))), _config(data, True), _tokenizer())
    metric = RequestLifecycleMetric(scheduled_time=0.0, start_time=0.0, end_time=9.0, request_data="", info=info, error=None)

    mismatch = correct_streamed_response_metrics(metric, _tokenizer())

    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert mismatch is False
    assert len(info.response_metrics.output_token_times) == 16
    assert compute_request_latency_metrics(metric)["time_to_first_token"] is not None


# Chat lines with 2 thinking words then 2 answer words, eval_count 4 -> thinking kept as reasoning, answer as content,
# 4 output tokens, no mismatch.
async def test_chat_thinking_streams_as_reasoning() -> None:
    data = OllamaChatAPIData(messages=[ChatMessage(role="user", content="q")])
    lines: List[Dict[str, object]] = [
        {"message": {"role": "assistant", "content": "", "thinking": " hmm"}, "done": False},
        {"message": {"role": "assistant", "content": "", "thinking": " ok"}, "done": False},
        {"message": {"role": "assistant", "content": " Paris"}, "done": False},
        {"message": {"role": "assistant", "content": " indeed"}, "done": False},
        {"message": {"role": "assistant", "content": ""}, "done": True, "prompt_eval_count": 3, "eval_count": 4},
    ]
    info = await data.process_response(_streamed(_ndjson(lines)), _config(data, True), _tokenizer())
    metric = RequestLifecycleMetric(scheduled_time=0.0, start_time=0.0, end_time=9.0, request_data="", info=info, error=None)

    mismatch = correct_streamed_response_metrics(metric, _tokenizer())

    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert data.model_response == " Paris indeed"
    assert len(info.response_metrics.reasoning_chunks) == 2
    assert len(info.response_metrics.chunk_times) == 2
    assert info.response_metrics.output_tokens == 4
    assert mismatch is False


# /api/generate's top-level thinking field -> reasoning, and the answer -> content.
def test_generate_thinking_field() -> None:
    line = {"response": " Paris", "thinking": " hmm", "done": False}

    assert (output_text(line), reasoning_text(line)) == (" Paris", " hmm")


# A chat line whose message.content or message.thinking is a list of content blocks, not a string -> no text.
@pytest.mark.parametrize("key", ["content", "thinking"])
def test_non_string_message_fields_are_not_text(key: str) -> None:
    line = {"message": {"role": "assistant", key: [{"type": "text", "text": " Paris"}]}, "done": False}

    assert (output_text(line), reasoning_text(line)) == (None, None)


# Two chat lines with only thinking " hmm" and " ok", no answer text and no done line -> a success with 2 reasoning
# chunks, no content and 2 output tokens.
async def test_stream_with_only_thinking_is_not_an_error() -> None:
    data = OllamaChatAPIData(messages=[ChatMessage(role="user", content="q")])
    lines: List[Dict[str, object]] = [
        {"message": {"role": "assistant", "content": "", "thinking": " hmm"}, "done": False},
        {"message": {"role": "assistant", "content": "", "thinking": " ok"}, "done": False},
    ]

    info = await data.process_response(_streamed(_ndjson(lines)), _config(data, True), _tokenizer())

    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert data.model_response == ""
    assert len(info.response_metrics.reasoning_chunks) == 2
    assert info.response_metrics.output_tokens == 2
    assert info.response_metrics.server_usage is None


# Stream lines with no counts and no done line -> text kept, prompt "a b c" counted client-side as 3, no usage.
@pytest.mark.parametrize("route", ROUTES)
async def test_stream_without_counts_counts_the_prompt_client_side(route: str) -> None:
    data = _record(route)
    info = await data.process_response(
        _streamed(_ndjson([_line(data, " x"), _line(data, " y")])), _config(data, True), _tokenizer()
    )

    assert data.model_response == " x y"
    assert info.request_metrics.text is not None and info.request_metrics.text.input_tokens == 3
    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert info.response_metrics.server_usage is None


# An empty body -> EmptyResponseError, not a zero-token success.
async def test_empty_stream_is_an_error() -> None:
    data = OllamaGenerateAPIData(prompt="p")

    with pytest.raises(EmptyResponseError):
        await data.process_response(_streamed([]), _config(data, True), _tokenizer())


# Only a done line with prompt_eval_count 5 and eval_count 0 (num_predict 0) -> a zero-token success.
async def test_stream_with_counts_but_no_text_is_not_an_error() -> None:
    data = OllamaGenerateAPIData(prompt="p")
    done = {"response": "", "done": True, "prompt_eval_count": 5, "eval_count": 0}

    info = await data.process_response(_streamed(_ndjson([done])), _config(data, True), _tokenizer())

    assert info.request_metrics.text is not None and info.request_metrics.text.input_tokens == 5
    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert info.response_metrics.output_tokens == 0


# One token, then the {"error": ...} line Ollama streams when generation fails mid-request -> InBandError.
async def test_stream_error_line_is_an_error() -> None:
    data = OllamaGenerateAPIData(prompt="p")
    chunks = _ndjson([_line(data, " a"), {"error": "an error was encountered while running the model"}])

    with pytest.raises(InBandError):
        await data.process_response(_streamed(chunks), _config(data, True), _tokenizer())


# A unary body with text " Paris, France." and 7 prompt / 2 completion tokens, on each route -> those counts,
# 2 output words.
@pytest.mark.parametrize("route", ROUTES)
async def test_unary_response(route: str) -> None:
    data = _record(route)
    body = _line(data, " Paris, France.", done=True, done_reason="stop", prompt_eval_count=7, eval_count=2)

    info = await data.process_response(_unary(body), _config(data, False), _tokenizer())

    assert data.model_response == " Paris, France."
    assert info.request_metrics.text is not None and info.request_metrics.text.input_tokens == 7
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 2
    assert info.response_metrics.server_usage == {"prompt_tokens": 7, "completion_tokens": 2}
    assert info.response_metrics.finish_reason == "stop"


# A unary chat body with thinking " hmm" and answer " Paris" -> both counted as output, 2 tokens.
async def test_unary_chat_counts_thinking() -> None:
    data = OllamaChatAPIData(messages=[ChatMessage(role="user", content="q")])
    body = {"message": {"role": "assistant", "content": " Paris", "thinking": " hmm"}, "done": True, "eval_count": 2}

    info = await data.process_response(_unary(body), _config(data, False), _tokenizer())

    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 2


# Unary bodies with only one of answer text, thinking text or token counts -> each a success, not EmptyResponseError:
# " Paris" alone is 1 output token, " hmm" alone is 1, and eval_count 0 with empty text is 0 with that usage.
@pytest.mark.parametrize(
    "body, output_tokens, usage",
    [
        ({"message": {"role": "assistant", "content": " Paris"}, "done": True}, 1, None),
        ({"message": {"role": "assistant", "content": "", "thinking": " hmm"}, "done": True}, 1, None),
        ({"message": {"role": "assistant", "content": ""}, "done": True, "eval_count": 0}, 0, {"completion_tokens": 0}),
    ],
    ids=["text-only", "thinking-only", "counts-only"],
)
async def test_unary_response_with_only_text_thinking_or_counts(
    body: Dict[str, object], output_tokens: int, usage: object
) -> None:
    data = OllamaChatAPIData(messages=[ChatMessage(role="user", content="q")])

    info = await data.process_response(_unary(body), _config(data, False), _tokenizer())

    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == output_tokens
    assert info.response_metrics.server_usage == usage


# A unary body with no text and no counts, or one that is not an object -> EmptyResponseError.
@pytest.mark.parametrize("body", [{"response": "", "done": True}, ["not", "an", "object"]])
async def test_unary_response_without_text_or_counts_is_an_error(body: object) -> None:
    data = OllamaGenerateAPIData(prompt="p")

    with pytest.raises(EmptyResponseError):
        await data.process_response(_unary(body), _config(data, False), _tokenizer())


# A 200 whose body is {"error": "..."} -> InBandError.
async def test_unary_error_payload_is_an_error() -> None:
    data = OllamaGenerateAPIData(prompt="p")

    with pytest.raises(InBandError):
        await data.process_response(_unary({"error": "model 'nope' not found"}), _config(data, False), _tokenizer())


# A done line with both counts, only one of them, or neither -> usage with what is there, or None. A string or a bool
# is not a count, and prompt_eval_cached_count 8 becomes prompt_tokens_details.cached_tokens beside a count.
@pytest.mark.parametrize(
    "line, expected",
    [
        ({"prompt_eval_count": 3, "eval_count": 4}, {"prompt_tokens": 3, "completion_tokens": 4}),
        ({"eval_count": 4}, {"completion_tokens": 4}),
        ({"prompt_eval_count": 3}, {"prompt_tokens": 3}),
        ({"prompt_eval_count": "3"}, None),
        ({"prompt_eval_count": True, "eval_count": False}, None),
        (
            {"prompt_eval_count": 11, "prompt_eval_cached_count": 8, "eval_count": 18},
            {"prompt_tokens": 11, "completion_tokens": 18, "prompt_tokens_details": {"cached_tokens": 8}},
        ),
        ({"prompt_eval_count": 11, "prompt_eval_cached_count": True}, {"prompt_tokens": 11}),
        ({"prompt_eval_cached_count": 8}, None),
        ({}, None),
    ],
)
def test_server_usage(line: Mapping[str, object], expected: object) -> None:
    assert server_usage(line) == expected


# A line with counts but no done: true leaves the state empty; the done line fills it.
def test_only_the_done_line_sets_the_counts() -> None:
    state = stream_state()

    assert parse_stream({"response": " a", "eval_count": 1, "done_reason": "stop"}, state) == " a"
    assert state.usage is None
    assert state.finish_reason is None
    assert parse_stream({"response": "", "done": True, "eval_count": 1, "done_reason": "length"}, state) is None
    assert state.usage == {"completion_tokens": 1}
    assert state.finish_reason == "length"


# done_reason values: non-empty strings come back verbatim; empty, null, non-string, or absent return None.
@pytest.mark.parametrize(
    "body, expected",
    [
        ({"done_reason": "stop"}, "stop"),
        ({"done_reason": "length"}, "length"),
        ({"done_reason": ""}, None),
        ({"done_reason": None}, None),
        ({"done_reason": 1}, None),
        ({}, None),
    ],
)
def test_finish_reason_reads_done_reason(body: Mapping[str, object], expected: object) -> None:
    assert finish_reason(body) == expected


# Ollama nests its output budget in options.num_predict and never sends ignore_eos.
async def test_requested_max_tokens_and_ignore_eos() -> None:
    data = OllamaGenerateAPIData(prompt="p", max_tokens=24)
    body = await data.to_request_body("m", max_tokens=16, ignore_eos=True, streaming=True)

    assert data.requested_max_tokens(body) == 24
    assert data.requested_ignore_eos(body) is None
    assert data.requested_max_tokens({"options": {"num_predict": True}}) is None
    assert data.requested_max_tokens({"options": {"num_predict": "16"}}) is None
    assert data.requested_max_tokens({"options": "not-a-dict"}) is None
    assert data.requested_max_tokens({}) is None
