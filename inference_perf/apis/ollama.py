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
"""Ollama's native /api/generate and /api/chat routes (#1000).

Both take the model, the input and an ``options`` object outside the OpenAI
envelope. A streamed response is newline-delimited JSON, not SSE: one object
per line, each carrying only its new text (``response`` on /api/generate,
``message.content`` on /api/chat), then a last object with ``done: true`` and
the token counts, ``prompt_eval_count`` and ``eval_count``. A unary response
is that last object with the whole text in it.

The output is a delta stream, so the text needs no per-request state. The
state from stream_state, the stream contract proposed in #909, only keeps the
counts from the done line.
"""

from abc import abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional

from aiohttp import ClientResponse

from inference_perf.apis import ChatMessage, InferenceAPIData, InferenceInfo, StreamedResponseMetrics, UnaryResponseMetrics
from inference_perf.apis.request_phase import report_server_request_id
from inference_perf.apis.response_errors import EmptyResponseError, InBandError, in_band_error
from inference_perf.apis.streaming_parser import parse_ndjson_stream
from inference_perf.config import APIConfig, APIType
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer


@dataclass
class OllamaStreamState:
    # The done line's counts under the OpenAI usage keys, once it has arrived.
    usage: Optional[Dict[str, object]] = None
    # The done line's stop reason (done_reason), verbatim, once it has arrived.
    finish_reason: Optional[str] = None


def stream_state() -> OllamaStreamState:
    return OllamaStreamState()


def finish_reason(body: Mapping[str, object]) -> Optional[str]:
    """The server's stop reason from Ollama's ``done_reason`` field, or None."""
    raw = body.get("done_reason")
    return raw if isinstance(raw, str) and raw else None


def parse_stream(chunk: Mapping[str, object], state: OllamaStreamState) -> Optional[str]:
    """The new output text in one streamed line, or None when it carries none.

    The done line keeps its token counts and stop reason in ``state``.
    """
    if chunk.get("done") is True:
        state.usage = server_usage(chunk)
        if reason := finish_reason(chunk):
            state.finish_reason = reason
    return output_text(chunk)


def _field(body: Mapping[str, object], top_level: str, message_key: str) -> Optional[str]:
    # /api/generate puts generated text at the top level, /api/chat inside message.
    value = body.get(top_level)
    if not isinstance(value, str):
        message = body.get("message")
        value = message.get(message_key) if isinstance(message, dict) else None
    return value if isinstance(value, str) and value else None


def output_text(body: Mapping[str, object]) -> Optional[str]:
    """Generated answer text in an Ollama body or stream line, or None without any."""
    return _field(body, "response", "content")


def reasoning_text(body: Mapping[str, object]) -> Optional[str]:
    """Thinking text in an Ollama body or stream line, or None without any."""
    return _field(body, "thinking", "thinking")


def _count(body: Mapping[str, object], key: str) -> Optional[int]:
    # A JSON true would pass isinstance(value, int), so a bool is not a count.
    value = body.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def server_usage(body: Mapping[str, object]) -> Optional[Dict[str, object]]:
    """prompt_eval_count, prompt_eval_cached_count and eval_count under the OpenAI usage keys the reports read.

    None without prompt_eval_count or eval_count. prompt_eval_count is the whole prompt and
    prompt_eval_cached_count the part of it read from the cache, as prompt_tokens and
    prompt_tokens_details.cached_tokens are on the OpenAI routes.
    """
    usage: Dict[str, object] = {}
    if (prompt_tokens := _count(body, "prompt_eval_count")) is not None:
        usage["prompt_tokens"] = prompt_tokens
    if (completion_tokens := _count(body, "eval_count")) is not None:
        usage["completion_tokens"] = completion_tokens
    if not usage:
        return None
    if (cached_tokens := _count(body, "prompt_eval_cached_count")) is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    return usage


class _OllamaAPIData(InferenceAPIData):
    """What /api/generate and /api/chat share: options, NDJSON streaming and the token counts."""

    max_tokens: int = 0
    model_response: str = ""

    @abstractmethod
    def _input(self) -> Dict[str, object]:
        """The route's input fields: prompt for /api/generate, messages for /api/chat."""
        raise NotImplementedError

    @abstractmethod
    def _client_prompt_tokens(self, tokenizer: CustomTokenizer) -> int:
        """Prompt tokens counted client-side, for a response without prompt_eval_count."""
        raise NotImplementedError

    def _resolve_prompt_tokens(self, usage: Optional[Dict[str, object]], tokenizer: CustomTokenizer) -> int:
        # The server's count when it reports one, as for completions.
        prompt_tokens = usage.get("prompt_tokens") if usage else None
        if isinstance(prompt_tokens, int):
            return prompt_tokens
        return self._client_prompt_tokens(tokenizer)

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        # Ollama has no option to generate past the end-of-sequence token, so ignore_eos is not sent.
        if self.max_tokens == 0:
            self.max_tokens = max_tokens
        return {
            "model": effective_model_name,
            **self._input(),
            # Ollama streams unless told not to.
            "stream": streaming,
            "options": {"num_predict": self.max_tokens},
        }

    def requested_max_tokens(self, payload: Mapping[str, object]) -> Optional[int]:
        options = payload.get("options")
        if not isinstance(options, Mapping):
            return None
        value = options.get("num_predict")
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        if config.streaming:
            state = stream_state()
            parsed = await parse_ndjson_stream(
                response,
                extract_content=lambda chunk: parse_stream(chunk, state),
                extract_reasoning=reasoning_text,
            )
            # A stream with neither text nor token counts is not a generation.
            if not parsed.output_text and not parsed.reasoning_text and state.usage is None:
                raise EmptyResponseError(parsed.raw_content)
            prompt_len = self._resolve_prompt_tokens(state.usage, tokenizer)
            output_len = _count_generated_tokens(tokenizer, parsed.output_text, parsed.reasoning_text)
            self.model_response = parsed.output_text
            return InferenceInfo(
                request_metrics=RequestMetrics(text=Text(input_tokens=prompt_len)),
                response_metrics=StreamedResponseMetrics(
                    response_chunks=parsed.response_chunks,
                    chunk_times=parsed.chunk_times,
                    output_tokens=output_len,
                    output_token_times=parsed.generated_chunk_times,
                    server_usage=state.usage,
                    finish_reason=state.finish_reason,
                    reasoning_chunks=parsed.reasoning_chunks,
                    reasoning_chunk_times=parsed.reasoning_chunk_times,
                ),
                lora_adapter=lora_adapter,
                extra_info={"raw_response": parsed.raw_content},
            )

        data = await response.json()
        report_server_request_id(data)
        # A 200 whose body is an error payload is that error, not a success.
        if (error_payload := in_band_error(data)) is not None:
            raise InBandError(error_payload)
        if not isinstance(data, dict):
            raise EmptyResponseError()
        usage = server_usage(data)
        text = output_text(data) or ""
        reasoning = reasoning_text(data) or ""
        if not text and not reasoning and usage is None:
            raise EmptyResponseError()
        prompt_len = self._resolve_prompt_tokens(usage, tokenizer)
        output_len = _count_generated_tokens(tokenizer, text, reasoning)
        self.model_response = text
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=prompt_len)),
            response_metrics=UnaryResponseMetrics(
                output_tokens=output_len, server_usage=usage, finish_reason=finish_reason(data)
            ),
            lora_adapter=lora_adapter,
        )


def _count_generated_tokens(tokenizer: CustomTokenizer, text: str, reasoning: str) -> int:
    # eval_count covers thinking and answer alike, so both count (#559).
    total = tokenizer.count_tokens(text, add_special_tokens=False)
    if reasoning:
        total += tokenizer.count_tokens(reasoning, add_special_tokens=False)
    return total


class OllamaGenerateAPIData(_OllamaAPIData):
    prompt: str

    def get_api_type(self) -> APIType:
        return APIType.OllamaGenerate

    def get_route(self) -> str:
        return "/api/generate"

    def _input(self) -> Dict[str, object]:
        # raw skips the model's prompt template, so the prompt reaches the model as written,
        # as a completion's does.
        return {"prompt": self.prompt, "raw": True}

    def _client_prompt_tokens(self, tokenizer: CustomTokenizer) -> int:
        return tokenizer.count_tokens(self.prompt)


class OllamaChatAPIData(_OllamaAPIData):
    messages: List[ChatMessage]

    def get_api_type(self) -> APIType:
        return APIType.OllamaChat

    def get_route(self) -> str:
        return "/api/chat"

    def _input(self) -> Dict[str, object]:
        messages: List[Dict[str, str]] = []
        for message in self.messages:
            if message.content is not None and not isinstance(message.content, str):
                raise ValueError("ollama_chat sends text messages only")
            messages.append({"role": message.role, "content": message.content or ""})
        return {"messages": messages}

    def _client_prompt_tokens(self, tokenizer: CustomTokenizer) -> int:
        # Without the server's count, the message text alone: the chat template's tokens are not counted.
        return sum(tokenizer.count_tokens(message.content) for message in self.messages if isinstance(message.content, str))
