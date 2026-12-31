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

"""The OpenAI Responses API (``POST /v1/responses``).

``ResponsesAPIData`` is stateless: every request carries the whole conversation as
``input`` and sets ``store: false``, so the server keeps nothing between turns and a
run measures the same work the chat path does. ``UserSessionResponsesAPIData``
(``user_session.py``) can also be stateful: it sets ``store: true`` and chains a turn
on the last one. Streamed text comes from ``response.output_text.delta`` events and
reasoning from ``response.reasoning_text.delta``; usage, status and the incomplete
reason come from the terminal ``response.completed`` / ``response.incomplete``
event, which is the only place the Responses stream reports them.
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Optional, TypedDict

from aiohttp import ClientResponse
from pydantic import PrivateAttr

from inference_perf.apis.base import InferenceAPIData, InferenceInfo, StreamedResponseMetrics, UnaryResponseMetrics
from inference_perf.apis.chat import ChatMessage
from inference_perf.apis.request_phase import report_server_request_id
from inference_perf.apis.response_errors import EmptyResponseError, InBandError, in_band_error
from inference_perf.apis.streaming_parser import parse_sse_stream
from inference_perf.config import APIConfig, APIType
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer

# Events that end a stream and carry the final response object.
_TERMINAL_EVENTS = frozenset({"response.completed", "response.incomplete", "response.failed"})


class ResponsesInputItem(TypedDict):
    type: str
    role: str
    content: str | list[dict[str, str]]


def _input_content(message: ChatMessage) -> str | list[dict[str, str]]:
    if message.content is None or isinstance(message.content, str):
        return message.content or ""
    # Earlier assistant turns are output the model produced; everything else is input.
    text_type = "output_text" if message.role == "assistant" else "input_text"
    parts: list[dict[str, str]] = []
    for part in message.content:
        if part.get("type") not in ("text", "input_text", "output_text"):
            raise ValueError(f"api.type responses sends text input only; got a '{part.get('type')}' content part")
        parts.append({"type": text_type, "text": str(part.get("text") or "")})
    return parts


def responses_input_item(message: ChatMessage) -> ResponsesInputItem:
    """One chat message as a Responses ``input`` message item."""
    if message.role == "tool" or message.tool_calls:
        raise ValueError("api.type responses does not send tool calls or tool results yet")
    return {"type": "message", "role": message.role, "content": _input_content(message)}


def responses_finish_reason(response: Mapping[str, object]) -> Optional[str]:
    """The response's ``status``, or its ``incomplete_details.reason`` when the status is incomplete.

    ``max_output_tokens`` is the Responses spelling of chat's ``length``; the value is kept verbatim.
    """
    status = response.get("status")
    if status == "incomplete":
        details = response.get("incomplete_details")
        reason = details.get("reason") if isinstance(details, dict) else None
        return str(reason) if reason else "incomplete"
    return str(status) if status else None


def responses_output_text(response: Mapping[str, object]) -> tuple[str, str]:
    """Output text and reasoning text of a unary response's ``output`` items."""
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    output = response.get("output")
    for item in output if isinstance(output, list) else []:
        content = item.get("content") if isinstance(item, dict) else None
        for part in content if isinstance(content, list) else []:
            if not isinstance(part, dict):
                continue
            if item.get("type") == "message" and part.get("type") == "output_text":
                text_parts.append(str(part.get("text") or ""))
            elif item.get("type") == "reasoning" and part.get("type") == "reasoning_text":
                reasoning_parts.append(str(part.get("text") or ""))
    return "".join(text_parts), "".join(reasoning_parts)


def _usage(response: Mapping[str, object]) -> Optional[dict[str, object]]:
    usage = response.get("usage")
    return {str(k): v for k, v in usage.items()} if isinstance(usage, dict) else None


def usage_count(usage: Optional[Mapping[str, object]], key: str) -> Optional[int]:
    """The count ``usage`` holds under ``key``, or None when it is missing or not an integer."""
    count = usage.get(key) if usage else None
    return count if isinstance(count, int) and not isinstance(count, bool) else None


def _failed_payload(data: Mapping[str, object]) -> Optional[str]:
    """JSON text of an ``error`` event or of a response whose status is ``failed``, else None.

    For a ``response.failed`` event it is the response object, whose top-level ``error``
    lets failures group by message rather than by event.
    """
    if data.get("type") == "error":
        return json.dumps(data)
    response = data.get("response") if data.get("type") == "response.failed" else data
    if isinstance(response, dict) and response.get("status") == "failed":
        return json.dumps(response)
    return None


@dataclass
class _StreamState:
    # The terminal response object and the first error event, as the stream delivers them.
    final: Optional[Mapping[str, object]] = None
    error: Optional[str] = None


def _build_responses_stream_handlers() -> tuple[
    Callable[[Mapping[str, object]], Optional[str]], Callable[[Mapping[str, object]], Optional[str]], _StreamState
]:
    state = _StreamState()

    def extract_content(data: Mapping[str, object]) -> Optional[str]:
        event_type = data.get("type")
        if event_type == "response.output_text.delta":
            delta = data.get("delta")
            return str(delta) if delta else None
        response = data.get("response")
        if event_type in _TERMINAL_EVENTS and isinstance(response, dict):
            state.final = response
        if state.error is None:
            state.error = _failed_payload(data)
        return None

    def extract_reasoning(data: Mapping[str, object]) -> Optional[str]:
        if data.get("type") == "response.reasoning_text.delta":
            delta = data.get("delta")
            return str(delta) if delta else None
        return None

    return extract_content, extract_reasoning, state


def _count_generated_tokens(tokenizer: CustomTokenizer, output_text: str, reasoning_text: str) -> int:
    # A continuation, not a sequence start: no special tokens, as the chat path counts it.
    total = tokenizer.count_tokens(output_text, add_special_tokens=False)
    if reasoning_text:
        total += tokenizer.count_tokens(reasoning_text, add_special_tokens=False)
    return total


class ResponsesAPIData(InferenceAPIData):
    messages: list[ChatMessage]
    max_tokens: int = 0
    # The response's id, which a stateful session (``UserSessionResponsesAPIData``) chains its next turn on.
    _response_id: Optional[str] = PrivateAttr(default=None)

    def get_api_type(self) -> APIType:
        return APIType.Responses

    def get_route(self) -> str:
        return "/v1/responses"

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        if self.max_tokens == 0:
            self.max_tokens = max_tokens
        return {
            "model": effective_model_name,
            "input": [responses_input_item(m) for m in self.messages],
            "max_output_tokens": self.max_tokens,
            "ignore_eos": ignore_eos,
            "stream": streaming,
            # The server keeps no response to chain from (vLLM defaults store to true). A stateful session sets it to true.
            "store": False,
        }

    def requested_max_tokens(self, payload: Mapping[str, object]) -> Optional[int]:
        value = payload.get("max_output_tokens")
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def _count_prompt_tokens(self, tokenizer: CustomTokenizer) -> int:
        return sum(
            tokenizer.count_tokens(
                msg.content
                if isinstance(msg.content, str)
                else "".join(
                    str(part.get("text") or "")
                    for part in msg.content
                    if part.get("type") in ("text", "input_text", "output_text")
                )
            )
            for msg in self.messages
            if msg.content
        )

    def _input_tokens(self, usage: Optional[Mapping[str, object]], tokenizer: CustomTokenizer) -> int:
        input_tokens = usage_count(usage, "input_tokens")
        return self._count_prompt_tokens(tokenizer) if input_tokens is None else input_tokens

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        if config.streaming:
            extract_content, extract_reasoning, state = _build_responses_stream_handlers()
            parsed = await parse_sse_stream(response, extract_content=extract_content, extract_reasoning=extract_reasoning)
            if state.error is not None:
                raise InBandError(state.error, parsed.raw_content)
            final = state.final or {}
            # Taken from the terminal event on purpose, though response.created already carries the id (#765): vLLM stores
            # a response right before its terminal event, so chaining on a stream that broke off earlier would get a 404.
            self._response_id = str(final["id"]) if final.get("id") else None
            usage = _usage(final)
            if not parsed.output_text and not parsed.reasoning_text and usage is None:
                raise EmptyResponseError(parsed.raw_content)
            return InferenceInfo(
                request_metrics=RequestMetrics(text=Text(input_tokens=self._input_tokens(usage, tokenizer))),
                response_metrics=StreamedResponseMetrics(
                    response_chunks=parsed.response_chunks,
                    chunk_times=parsed.chunk_times,
                    output_tokens=_count_generated_tokens(tokenizer, parsed.output_text, parsed.reasoning_text),
                    output_token_times=parsed.generated_chunk_times,
                    server_usage=usage,
                    finish_reason=responses_finish_reason(final),
                    reasoning_chunks=parsed.reasoning_chunks,
                    reasoning_chunk_times=parsed.reasoning_chunk_times,
                ),
                lora_adapter=lora_adapter,
                extra_info={"raw_response": parsed.raw_content, "output_text": parsed.output_text},
            )

        data = await response.json()
        report_server_request_id(data)
        if not isinstance(data, dict):
            raise EmptyResponseError()
        # A 200 whose body is an error payload is that error, not a success.
        if (error_payload := in_band_error(data) or _failed_payload(data)) is not None:
            raise InBandError(error_payload)
        self._response_id = str(data["id"]) if data.get("id") else None
        output_text, reasoning_text = responses_output_text(data)
        usage = _usage(data)
        if not output_text and not reasoning_text and usage is None:
            raise EmptyResponseError()
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=self._input_tokens(usage, tokenizer))),
            response_metrics=UnaryResponseMetrics(
                output_tokens=_count_generated_tokens(tokenizer, output_text, reasoning_text),
                server_usage=usage,
                finish_reason=responses_finish_reason(data),
            ),
            lora_adapter=lora_adapter,
            extra_info={"output_text": output_text},
        )
