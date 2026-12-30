# Copyright 2025 The Kubernetes Authors.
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

"""
Shared utilities for parsing streaming responses: Server-Sent Events (SSE) and
newline-delimited JSON (NDJSON).

This module provides common functionality for parsing streaming responses from
LLM APIs, reducing code duplication across different API types.
"""

import heapq
import json
import re
import time
from typing import Any, Callable, List, Mapping, NamedTuple, Optional

from aiohttp import ClientResponse

from inference_perf.apis.request_phase import notify_first_token, notify_server_request_id, server_request_id_of
from inference_perf.apis.response_errors import InBandError, in_band_error
from inference_perf.apis.tool_output import chat_tool_call_deltas, tool_argument_deltas, tool_name_deltas


class ParsedSSEStream(NamedTuple):
    """Result of ``parse_sse_stream``, split by generation channel.

    Content, reasoning and tool output are tracked separately. TTFT, TPOT, ITL and output
    length count all three channels, since the server generates and counts
    reasoning tokens like any other (#559). Time to first output token reads
    the non-reasoning channels.
    """

    # Concatenated delta.content text.
    output_text: str
    # Timestamps for content-bearing chunks only. Role-only deltas, usage-only
    # chunks, [DONE] signals, and unparseable messages are excluded so they
    # don't corrupt downstream TPOT/TTFT/ITL.
    chunk_times: List[float]
    # The raw string content of the entire stream.
    raw_content: str
    # Raw JSON strings of content-bearing chunks, 1:1 with chunk_times.
    response_chunks: List[str]
    # Merged `usage` fields from chunks that carried one (e.g. OpenAI trailing
    # `{"choices":[],"usage":{...}}` or Anthropic `message.usage` /
    # `message_delta.usage`). None if the server didn't emit usage.
    server_usage: Optional[dict[str, Any]]
    # Concatenated reasoning-channel text, when extract_reasoning is given.
    # Includes reasoning from chunks that also carried content.
    reasoning_text: str
    # Raw JSON strings of reasoning-only chunks, 1:1 with
    # reasoning_chunk_times. A chunk carrying both channels is recorded once,
    # in response_chunks.
    reasoning_chunks: List[str]
    # Timestamps for reasoning-only chunks.
    reasoning_chunk_times: List[float]

    # Tool-only chunks. Mixed chunks are recorded once, in content or reasoning.
    tool_chunks: List[str]
    tool_chunk_times: List[float]
    tool_names: List[str]
    tool_arguments: List[str]
    tool_calls: List[dict[str, Any]]
    has_tool_calls: bool
    # One arrival time per token id the server returned (vLLM return_token_ids).
    # Covers tokens whose text never reaches the client: tool-call wrappers,
    # the end token, deltas a parser swallowed. Empty when no chunk carried ids.
    token_id_times: List[float]
    # The last non-null reason the server gave for ending generation (OpenAI
    # `choices[0].finish_reason`, Anthropic `message_delta.delta.stop_reason`),
    # verbatim. None when no frame carried one. Used by replay (#1072) and
    # report/validation accounting (#655).
    finish_reason: Optional[str] = None

    @property
    def generated_chunk_times(self) -> List[float]:
        """Arrival times of every chunk that carried generated text, in order.

        Each chunk sits in exactly one channel list, so merging the sorted
        lists gives one timestamp per chunk, including tool-only deltas.
        """
        return list(heapq.merge(self.chunk_times, self.reasoning_chunk_times, self.tool_chunk_times))


def chunk_token_id_count(data: Mapping[str, object]) -> int:
    """How many generated token ids a chunk carries, over all its choices."""
    choices = data.get("choices")
    if not isinstance(choices, list):
        return 0
    return sum(
        len(token_ids)
        for choice in choices
        if isinstance(choice, dict) and isinstance(token_ids := choice.get("token_ids"), list)
    )


def finish_reason_of(data: Mapping[str, object]) -> Optional[str]:
    """The server's stated reason for ending generation carried by one parsed
    body or stream frame, or None if this one carries none.

    OpenAI-shaped payloads put it at ``choices[0].finish_reason`` (null on every
    streamed chunk until the terminating one); Anthropic puts ``stop_reason`` on
    the unary body and inside the ``message_delta`` event's ``delta``. Absent,
    null, and empty values return None so a frame that only changes usage never
    overwrites a real reason. The value is returned verbatim, so ``length`` and
    ``max_tokens`` are the two spellings of "the requested budget was delivered".
    """
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0]
        if isinstance(choice, dict) and (reason := choice.get("finish_reason")):
            return str(reason)
    for holder in (data, data.get("delta")):
        if isinstance(holder, dict) and holder.get("stop_reason"):
            return str(holder["stop_reason"])
    return None


class StreamInterruptedError(Exception):
    """Raised when an SSE stream fails partway through being read.

    Carries the raw bytes received before the failure (``raw_content``) so
    callers can still surface what the server actually sent, which is the whole
    point of per-request error capture. The triggering exception is preserved as
    ``original`` so callers can report its real type and message rather than this
    wrapper's.
    """

    def __init__(self, original: Exception, raw_content: str) -> None:
        super().__init__(str(original))
        self.original = original
        self.raw_content = raw_content


class _SSEStreamParser:
    """Internal stateful parser for Server-Sent Events (SSE) streaming responses."""

    _LINE_ENDING = re.compile(rb"\r\n|\r|\n")

    def __init__(
        self,
        extract_content: Callable[[dict[str, Any]], Optional[str]],
        extract_reasoning: Optional[Callable[[dict[str, Any]], Optional[str]]] = None,
    ) -> None:
        self.extract_content = extract_content
        self.extract_reasoning = extract_reasoning
        self.output_text_parts: List[str] = []
        self.chunk_times: List[float] = []
        self.raw_content_chunks: List[bytes] = []
        self.response_chunks: List[str] = []
        self.server_usage: Optional[dict[str, Any]] = None
        self.reasoning_text_parts: List[str] = []
        self.reasoning_chunks: List[str] = []
        self.reasoning_chunk_times: List[float] = []
        # First in-band error payload seen. Reading continues past it so the raw
        # body is complete and the connection drains normally; the raise happens
        # once the stream ends. If the stream breaks after it, the error payload
        # is still the failure worth reporting, not the transport symptom.
        self.error_payload: Optional[str] = None
        self.tool_chunks: List[str] = []
        self.tool_chunk_times: List[float] = []
        self.tool_name_parts: dict[int, List[str]] = {}
        self.tool_argument_parts: dict[int, List[str]] = {}
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.token_id_times: List[float] = []
        # Last non-empty stop reason seen in any frame. OpenAI sends it on the
        # final content chunk; Anthropic on `message_delta`. None when absent.
        self.finish_reason: Optional[str] = None
        self.buffer = bytearray()
        self.data_lines: List[bytes] = []
        self.skip_lf = False
        self.done = False
        self._generating = False
        self._server_request_id_seen = False

    def process_data_payload(self, data_bytes: bytes, message_time: float) -> None:
        """Parse JSON payload, extract usage, extract text content, and record metrics."""
        try:
            data_str = data_bytes.decode("utf-8", errors="ignore")
            data = json.loads(data_str)
            # Reported once read, so the ID survives an error raised later in the stream.
            if not self._server_request_id_seen and (request_id := server_request_id_of(data)) is not None:
                self._server_request_id_seen = True
                notify_server_request_id(request_id)
            if self.error_payload is None:
                self.error_payload = in_band_error(data)
            if reason := finish_reason_of(data):
                self.finish_reason = reason
            if b"usage" in data_bytes or b"message" in data_bytes:
                usage = data.get("usage")
                if not isinstance(usage, dict):
                    message_data = data.get("message")
                    if isinstance(message_data, dict):
                        usage = message_data.get("usage")
                if isinstance(usage, dict):
                    if self.server_usage is None:
                        self.server_usage = dict(usage)
                    else:
                        self.server_usage.update(usage)
            # Read before the text: a chunk can carry ids and no delta the client can see.
            token_id_count = 0
            if b"token_ids" in data_bytes:
                token_id_count = chunk_token_id_count(data)
                self.token_id_times.extend([message_time] * token_id_count)
            for call in chat_tool_call_deltas(data):
                index = call["index"]
                target = self.tool_calls.setdefault(index, {"id": "", "type": "function", "function": {"name": ""}})
                if call["id"]:
                    target["id"] = call["id"]
            names = tool_name_deltas(data)
            for index, fragment in names:
                self.tool_name_parts.setdefault(index, []).append(fragment)
            arguments = tool_argument_deltas(data)
            for index, fragment in arguments:
                self.tool_argument_parts.setdefault(index, []).append(fragment)
            reasoning = self.extract_reasoning(data) if self.extract_reasoning is not None else None
            if reasoning:
                self.reasoning_text_parts.append(reasoning)
            if content := self.extract_content(data):
                self.output_text_parts.append(content)
                self.chunk_times.append(message_time)
                self.response_chunks.append(data_str)
            elif reasoning:
                self.reasoning_chunk_times.append(message_time)
                self.reasoning_chunks.append(data_str)
            elif any(fragment for _, fragment in [*names, *arguments]):
                self.tool_chunks.append(data_str)
                self.tool_chunk_times.append(message_time)
            elif not token_id_count:
                return
            # Notify once, on the first chunk with generated tokens or text.
            if not self._generating:
                self._generating = True
                notify_first_token()
        except (json.JSONDecodeError, IndexError):
            pass

    async def parse(self, response: ClientResponse) -> ParsedSSEStream:
        buffer = self.buffer
        data_lines = self.data_lines
        raw_chunks_append = self.raw_content_chunks.append
        process_data_payload = self.process_data_payload
        perf_counter = time.perf_counter
        line_ending = self._LINE_ENDING

        try:
            async for chunk in response.content.iter_any():
                raw_chunks_append(chunk)
                if self.done:
                    continue

                message_time = perf_counter()

                # Fast-path: standalone single SSE frame when buffer is empty
                if not buffer and not data_lines and not self.skip_lf and chunk.startswith(b"data:"):
                    data_bytes: Optional[bytes] = None
                    if chunk.endswith(b"\n\n") and chunk.count(b"\n") == 2 and b"\r" not in chunk:
                        data_bytes = chunk[6:-2] if chunk.startswith(b"data: ") else chunk[5:-2]
                    elif (
                        chunk.endswith(b"\r\n\r\n")
                        and chunk.count(b"\r") == 2
                        and chunk.count(b"\n") == 2
                        and chunk.count(b"\r\n") == 2
                    ):
                        data_bytes = chunk[6:-4] if chunk.startswith(b"data: ") else chunk[5:-4]

                    if data_bytes is not None:
                        if data_bytes.strip() == b"[DONE]":
                            self.done = True
                            continue
                        process_data_payload(data_bytes, message_time)
                        continue

                # Fallback path: fragmented or multi-message stream buffering
                buffer.extend(chunk)
                # A CR terminates a line immediately; swallow its optional LF even
                # when the pair straddles network chunks.
                if self.skip_lf and buffer:
                    if buffer[0:1] == b"\n":
                        del buffer[0:1]
                    self.skip_lf = False
                scan_pos = 0
                while match := line_ending.search(buffer, scan_pos):
                    line = bytes(buffer[scan_pos : match.start()])
                    self.skip_lf = match.group() == b"\r" and match.end() == len(buffer)
                    scan_pos = match.end()
                    if line:
                        field, separator, value = line.partition(b":")
                        if field == b"data":
                            data_lines.append(bytes(value.removeprefix(b" ") if separator else b""))
                        continue
                    if not data_lines:
                        continue
                    data_bytes = b"\n".join(data_lines)
                    data_lines.clear()
                    message_time = perf_counter()
                    if data_bytes.strip() == b"[DONE]":
                        self.done = True
                        break
                    process_data_payload(data_bytes, message_time)
                if scan_pos > 0:
                    if scan_pos == len(buffer):
                        buffer.clear()
                    else:
                        del buffer[:scan_pos]
        except Exception as e:
            raise self._interrupted(e) from e
        return self._result()

    def _interrupted(self, e: Exception) -> Exception:
        """The error to raise for a stream that broke partway.

        A truncated stream, a dropped connection, or a proxy that 200s then sends an
        error page. The bytes received so far go with it so the caller can still record
        what the server actually sent instead of an empty response body.
        """
        raw_str = b"".join(self.raw_content_chunks).decode("utf-8", errors="ignore")
        if self.error_payload is not None:
            return InBandError(self.error_payload, raw_str)
        return StreamInterruptedError(e, raw_str)

    def _result(self) -> ParsedSSEStream:
        output_text = "".join(self.output_text_parts)
        raw_content = b"".join(self.raw_content_chunks).decode("utf-8", errors="ignore")
        if self.error_payload is not None:
            raise InBandError(self.error_payload, raw_content)
        return ParsedSSEStream(
            output_text=output_text,
            chunk_times=self.chunk_times,
            raw_content=raw_content,
            response_chunks=self.response_chunks,
            server_usage=self.server_usage,
            reasoning_text="".join(self.reasoning_text_parts),
            reasoning_chunks=self.reasoning_chunks,
            reasoning_chunk_times=self.reasoning_chunk_times,
            tool_chunks=self.tool_chunks,
            tool_chunk_times=self.tool_chunk_times,
            tool_names=["".join(parts) for parts in self.tool_name_parts.values()],
            tool_arguments=["".join(parts) for parts in self.tool_argument_parts.values()],
            tool_calls=[
                {
                    **call,
                    "function": {
                        "name": "".join(self.tool_name_parts[index]),
                        "arguments": "".join(self.tool_argument_parts[index]),
                    },
                }
                for index, call in sorted(self.tool_calls.items())
            ],
            has_tool_calls=bool(self.tool_argument_parts),
            token_id_times=self.token_id_times,
            finish_reason=self.finish_reason,
        )


class _NDJSONStreamParser(_SSEStreamParser):
    """Newline-delimited JSON: one JSON object per line, with no SSE framing and no [DONE].

    Each line goes through the same payload handling as an SSE data frame, so
    usage, in-band errors, channels and the first-token signal behave the same.
    """

    async def parse(self, response: ClientResponse) -> ParsedSSEStream:
        buffer = self.buffer
        perf_counter = time.perf_counter
        message_time = perf_counter()
        try:
            async for chunk in response.content.iter_any():
                self.raw_content_chunks.append(chunk)
                message_time = perf_counter()
                buffer.extend(chunk)
                start = 0
                while (end := buffer.find(b"\n", start)) != -1:
                    line = bytes(buffer[start:end]).strip()
                    start = end + 1
                    if line:
                        self.process_data_payload(line, message_time)
                if start:
                    del buffer[:start]
            # A last line without a newline after it is still a line.
            if line := bytes(buffer).strip():
                self.process_data_payload(line, message_time)
        except Exception as e:
            raise self._interrupted(e) from e
        return self._result()


async def parse_sse_stream(
    response: ClientResponse,
    extract_content: Callable[[dict[str, Any]], Optional[str]],
    extract_reasoning: Optional[Callable[[dict[str, Any]], Optional[str]]] = None,
) -> ParsedSSEStream:
    """
    Parse Server-Sent Events (SSE) stream and extract content.

    This function handles the common SSE parsing logic used across different
    API types (chat completions, text completions, etc.). It processes the
    streaming response chunk by chunk, extracting content using the provided
    extraction function.

    Args:
        response: The HTTP response with streaming content
        extract_content: Function to extract text content from parsed JSON data.
                        Should return the text content or None if not found.
                        Example: lambda data: data.get("choices", [{}])[0].get("delta", {}).get("content")
        extract_reasoning: Optional function to extract reasoning-channel text
                        (e.g. delta.reasoning_content) from parsed JSON data.
                        Chunks bearing reasoning but no content are recorded in
                        the reasoning_* fields of the result, not in
                        chunk_times/response_chunks, so chunk_times stays the
                        non-reasoning channels.

    Returns:
        A ParsedSSEStream; see its field comments.

    Raises:
        InBandError: a frame carried a top-level ``error`` payload (a 200 whose
            failure is in the body). The rest of the stream is still read so
            the exception's ``raw_content`` holds the whole body.
        StreamInterruptedError: the stream broke before it ended.
    """
    return await _SSEStreamParser(extract_content, extract_reasoning).parse(response)


async def parse_ndjson_stream(
    response: ClientResponse,
    extract_content: Callable[[Mapping[str, object]], Optional[str]],
    extract_reasoning: Optional[Callable[[Mapping[str, object]], Optional[str]]] = None,
) -> ParsedSSEStream:
    """Parse a newline-delimited JSON stream (Ollama's /api routes) the way parse_sse_stream parses SSE.

    Each non-empty line is one JSON object, read with the same extractors and
    recorded with the same timing as an SSE data frame. The stream ends when the
    body does. Raises the same errors as parse_sse_stream.
    """
    return await _NDJSONStreamParser(extract_content, extract_reasoning).parse(response)
