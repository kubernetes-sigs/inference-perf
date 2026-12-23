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

import json
from collections.abc import Callable, Mapping
from typing import Any

from aiohttp import ClientResponse

from inference_perf.apis.tool_output import chat_tool_calls, count_tool_tokens, message_tool_texts
from inference_perf.apis.base import InferenceAPIData, InferenceInfo, StreamedResponseMetrics, UnaryResponseMetrics
from inference_perf.apis.chat import ChatMessage
from inference_perf.apis.image_parts import is_image_part, openai_image_to_part
from inference_perf.apis.response_errors import EmptyResponseError, InBandError, in_band_error
from inference_perf.apis.streaming_parser import ParsedSSEStream, finish_reason_of, parse_sse_stream
from inference_perf.apis.unary_response import AnthropicMessagesResponse
from inference_perf.config import APIConfig, APIType
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer


ANTHROPIC_VERSION = "2023-06-01"


def anthropic_prompt_tokens(server_usage: Mapping[str, object] | None) -> int | None:
    """Whole prompt size from a Messages API ``usage`` dict, or None when it has no ``input_tokens``.

    ``input_tokens`` leaves out the tokens read from and written to the prompt cache, which are
    reported in their own fields, so the three are added up.
    """
    uncached = server_usage.get("input_tokens") if server_usage else None
    if server_usage is None or not isinstance(uncached, (int, float)):
        return None
    cache_counts = (server_usage.get("cache_read_input_tokens"), server_usage.get("cache_creation_input_tokens"))
    return int(uncached) + sum(int(count) for count in cache_counts if isinstance(count, (int, float)))


def _content_text(content: str | list[dict[str, Any]] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(
        part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in ("text", "input_text")
    )


def _tool_input(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str) and arguments:
        try:
            parsed = json.loads(arguments)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"arguments": arguments}
    return {}


def _tool_arguments(tool_input: Any) -> str:
    if isinstance(tool_input, str):
        return tool_input
    return json.dumps(tool_input if isinstance(tool_input, dict) else {}, ensure_ascii=False)


def _anthropic_image(part: dict[str, Any]) -> dict[str, Any] | None:
    """Convert an OpenAI ``image_url`` part to an Anthropic ``image`` block."""
    image = openai_image_to_part(part)
    if image["type"] == "blob":
        return {"type": "image", "source": {"type": "base64", "media_type": image["mime_type"], "data": image["content"]}}
    if image["type"] == "uri":
        return {"type": "image", "source": {"type": "url", "url": image["uri"]}}
    return None


def _anthropic_content(content: str | list[dict[str, Any]] | None) -> str | list[dict[str, Any]]:
    if content is None:
        return ""
    if isinstance(content, str):
        return content

    blocks: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type in ("text", "tool_use", "tool_result", "image"):
            blocks.append(block)
        elif block_type == "input_text":
            blocks.append({"type": "text", "text": block.get("text", "")})
        elif block_type == "image_url" and (image := _anthropic_image(block)) is not None:
            blocks.append(image)
    return blocks


def _anthropic_message(message: ChatMessage) -> dict[str, Any] | None:
    if message.role == "system":
        return None

    if message.role == "tool":
        # A tool result holding an image (a screenshot) keeps it as an image block.
        has_image = isinstance(message.content, list) and any(is_image_part(part) for part in message.content)
        return {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": message.tool_call_id or "",
                    "content": _anthropic_content(message.content) if has_image else _content_text(message.content),
                }
            ],
        }

    if message.tool_calls:
        content_blocks: list[dict[str, Any]] = []
        text = _content_text(message.content)
        if text:
            content_blocks.append({"type": "text", "text": text})
        for tool_call in message.tool_calls:
            function = tool_call.get("function") or {}
            content_blocks.append(
                {
                    "type": "tool_use",
                    "id": tool_call.get("id", ""),
                    "name": function.get("name", ""),
                    "input": _tool_input(function.get("arguments")),
                }
            )
        return {"role": "assistant", "content": content_blocks}

    role = "assistant" if message.role == "assistant" else "user"
    return {"role": role, "content": _anthropic_content(message.content)}


def _anthropic_tool(tool: dict[str, Any]) -> dict[str, Any]:
    function_candidate = tool.get("function")
    function: dict[str, Any] = function_candidate if isinstance(function_candidate, dict) else tool
    name = function.get("name", "")
    result = {
        "name": name,
        "input_schema": function.get("parameters") or {"type": "object", "properties": {}},
    }
    if function.get("description") is not None:
        result["description"] = function["description"]
    return result


def parse_anthropic_thinking(content: Any) -> str:
    """Concatenated text of a non-streamed response's `thinking` blocks.

    Redacted thinking carries no text, so it has nothing to count here.
    """
    if not isinstance(content, list):
        return ""
    return "".join(
        str(block.get("thinking", "")) for block in content if isinstance(block, dict) and block.get("type") == "thinking"
    )


def count_anthropic_output_tokens(tokenizer: CustomTokenizer, output_text: str, thinking_text: str) -> int:
    """Client-side output-token count; usage.output_tokens is kept separately in server_usage (#559)."""
    # Generated text is a continuation, so no BOS, matching _count_generated_tokens in chat.py.
    total = tokenizer.count_tokens(output_text, add_special_tokens=False)
    if thinking_text:
        total += tokenizer.count_tokens(thinking_text, add_special_tokens=False)
    return total


def parse_anthropic_content(content: Any) -> tuple[str, dict[str, Any] | None]:
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    if not isinstance(content, list):
        return "", None

    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            text_parts.append(str(block.get("text", "")))
        elif block.get("type") == "tool_use":
            tool_calls.append(
                {
                    "id": block.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": _tool_arguments(block.get("input")),
                    },
                }
            )

    output_text = "".join(text_parts)
    if tool_calls:
        output_message: dict[str, Any] = {"role": "assistant", "tool_calls": tool_calls}
        if output_text:
            output_message["content"] = output_text
        return output_text, output_message
    return output_text, {"role": "assistant", "content": output_text}


def build_anthropic_request_body(
    messages: list[ChatMessage],
    tool_definitions: list[dict[str, Any]] | None,
    effective_model_name: str,
    max_tokens: int,
    streaming: bool,
) -> RequestBody:
    system_prompt = "\n\n".join(_content_text(message.content) for message in messages if message.role == "system")
    anthropic_messages = [converted for message in messages if (converted := _anthropic_message(message)) is not None]

    payload: dict[str, Any] = {
        "model": effective_model_name,
        "messages": anthropic_messages,
        "max_tokens": max_tokens,
        "stream": streaming,
    }
    if system_prompt:
        payload["system"] = system_prompt
    if tool_definitions:
        payload["tools"] = [_anthropic_tool(tool) for tool in tool_definitions]
    return payload


def count_anthropic_prompt_tokens(
    messages: list[ChatMessage], tokenizer: CustomTokenizer, tool_definitions: list[dict[str, Any]] | None = None
) -> int:
    total = sum(tokenizer.count_tokens(_content_text(message.content)) for message in messages)
    if tool_definitions:
        total += tokenizer.count_tokens(json.dumps(tool_definitions, ensure_ascii=False))
    return total


def _event_index(data: dict[str, Any], fallback: int) -> int:
    index = data.get("index")
    return index if isinstance(index, int) else fallback


def _extract_anthropic_thinking(data: dict[str, Any]) -> str | None:
    """Thinking text from a streamed event: a thinking_delta, or a thinking block that opens with text."""
    event_type = data.get("type")
    if event_type == "content_block_start":
        block = data.get("content_block") or {}
        if isinstance(block, dict) and block.get("type") == "thinking" and block.get("thinking"):
            return str(block["thinking"])
    elif event_type == "content_block_delta":
        delta = data.get("delta") or {}
        if isinstance(delta, dict) and delta.get("type") == "thinking_delta" and delta.get("thinking"):
            return str(delta["thinking"])
    return None


def _build_anthropic_stream_handlers() -> tuple[Callable[[dict[str, Any]], str | None], Callable[[str], dict[str, Any]]]:
    tool_calls_by_index: dict[int, dict[str, Any]] = {}
    tool_argument_parts: dict[int, list[str]] = {}

    def extract_content(data: dict[str, Any]) -> str | None:
        event_type = data.get("type")
        if event_type == "content_block_start":
            block = data.get("content_block") or {}
            if not isinstance(block, dict):
                return None

            index = _event_index(data, len(tool_calls_by_index))
            block_type = block.get("type")
            if block_type == "tool_use":
                tool_calls_by_index[index] = {
                    "id": block.get("id", ""),
                    "type": "function",
                    "function": {"name": block.get("name", ""), "arguments": ""},
                }
                tool_input = block.get("input")
                if tool_input:
                    tool_argument_parts.setdefault(index, []).append(_tool_arguments(tool_input))
            elif block_type == "text" and block.get("text"):
                return str(block["text"])

        elif event_type == "content_block_delta":
            delta = data.get("delta") or {}
            if not isinstance(delta, dict):
                return None

            delta_type = delta.get("type")
            if delta_type == "text_delta":
                text = delta.get("text", "")
                return str(text) if text else None
            if delta_type == "input_json_delta":
                partial_json = delta.get("partial_json", "")
                if partial_json:
                    index = _event_index(data, 0)
                    tool_argument_parts.setdefault(index, []).append(str(partial_json))

        return None

    def output_message(output_text: str) -> dict[str, Any]:
        tool_calls: list[dict[str, Any]] = []
        for index in sorted(tool_calls_by_index):
            tool_call = tool_calls_by_index[index]
            function = dict(tool_call["function"])
            function["arguments"] = "".join(tool_argument_parts.get(index, []))
            tool_calls.append(
                {
                    "id": tool_call["id"],
                    "type": tool_call["type"],
                    "function": function,
                }
            )

        if tool_calls:
            message: dict[str, Any] = {"role": "assistant", "tool_calls": tool_calls}
            if output_text:
                message["content"] = output_text
            return message

        return {"role": "assistant", "content": output_text}

    return extract_content, output_message


async def parse_anthropic_stream_response(response: ClientResponse) -> tuple[ParsedSSEStream, dict[str, Any]]:
    """Parse a streamed Messages response into the parsed stream and the assistant message it built."""
    extract_content, build_output_message = _build_anthropic_stream_handlers()
    parsed = await parse_sse_stream(
        response,
        extract_content=extract_content,
        extract_reasoning=_extract_anthropic_thinking,
    )
    return parsed, build_output_message(parsed.output_text)


class AnthropicMessagesAPIData(InferenceAPIData):
    messages: list[ChatMessage]
    max_tokens: int = 0
    tool_definitions: list[dict[str, Any]] | None = None

    def get_api_type(self) -> APIType:
        return APIType.AnthropicMessages

    def get_route(self) -> str:
        return "/v1/messages"

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        if self.max_tokens == 0:
            self.max_tokens = max_tokens
        return build_anthropic_request_body(
            self.messages,
            self.tool_definitions,
            effective_model_name,
            self.max_tokens,
            streaming,
        )

    def _count_prompt_tokens(self, tokenizer: CustomTokenizer) -> int:
        return count_anthropic_prompt_tokens(self.messages, tokenizer, self.tool_definitions)

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: str | None = None
    ) -> InferenceInfo:
        # The streaming branch always builds a message dict; the unary branch gets None back from
        # parse_anthropic_content when the response carries no content blocks.
        output_message: dict[str, Any] | None
        if config.streaming:
            parsed, output_message = await parse_anthropic_stream_response(response)
            output_text, server_usage = parsed.output_text, parsed.server_usage
            input_tokens = anthropic_prompt_tokens(server_usage)
            output_len = count_anthropic_output_tokens(tokenizer, output_text, parsed.reasoning_text)
            output_len += count_tool_tokens(tokenizer, [*parsed.tool_names, *parsed.tool_arguments])
            return InferenceInfo(
                request_metrics=RequestMetrics(
                    text=Text(input_tokens=input_tokens if input_tokens is not None else self._count_prompt_tokens(tokenizer))
                ),
                response_metrics=StreamedResponseMetrics(
                    response_chunks=parsed.response_chunks,
                    chunk_times=parsed.chunk_times,
                    output_tokens=output_len,
                    output_token_times=parsed.generated_chunk_times,
                    server_usage=server_usage,
                    finish_reason=parsed.finish_reason,
                    reasoning_chunks=parsed.reasoning_chunks,
                    reasoning_chunk_times=parsed.reasoning_chunk_times,
                    tool_chunks=parsed.tool_chunks,
                    tool_chunk_times=parsed.tool_chunk_times,
                    has_tool_calls=parsed.has_tool_calls,
                ),
                lora_adapter=lora_adapter,
                extra_info={"raw_response": parsed.raw_content, "output_message": output_message, "output_text": output_text},
            )

        data = await response.json()
        # A 200 whose body is an error payload is that error, not a success.
        if (error_payload := in_band_error(data)) is not None:
            raise InBandError(error_payload)
        # A body without the Messages shape fails here instead of reading as an empty response.
        validated = AnthropicMessagesResponse.model_validate(data)
        usage = data.get("usage") or {}
        output_text, output_message = parse_anthropic_content(data.get("content"))
        thinking_text = parse_anthropic_thinking(data.get("content"))
        # No text, no thinking, no valid tool call, no usage and no stop reason means the body is not a response at all.
        if (
            not output_text
            and not thinking_text
            and not chat_tool_calls(output_message)
            and validated.usage is None
            and finish_reason_of(data) is None
        ):
            raise EmptyResponseError()
        input_tokens = anthropic_prompt_tokens(usage)
        output_len = count_anthropic_output_tokens(tokenizer, output_text, thinking_text)
        output_len += count_tool_tokens(tokenizer, message_tool_texts(output_message))
        extra_info: dict[str, Any] = {
            "stop_reason": data.get("stop_reason"),
            "output_message": output_message,
            "output_text": output_text,
        }
        return InferenceInfo(
            request_metrics=RequestMetrics(
                text=Text(input_tokens=input_tokens if input_tokens is not None else self._count_prompt_tokens(tokenizer))
            ),
            response_metrics=UnaryResponseMetrics(
                output_tokens=output_len, server_usage=usage or None, finish_reason=finish_reason_of(data)
            ),
            lora_adapter=lora_adapter,
            extra_info=extra_info,
        )
