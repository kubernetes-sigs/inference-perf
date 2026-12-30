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
"""TGI's native /generate and /generate_stream routes (#996).

The request is ``inputs`` plus ``parameters``, outside the OpenAI envelope.
Every request sets ``parameters.details``: without it TGI returns neither the
stop reason nor its token counts.

/generate_stream sends one SSE event per generated token, special tokens such
as the closing EOS included, and the last event adds ``details``. Each event is
one token time: the report keeps that timeline and checks its length against
``details.generated_tokens``. The output length is the visible text counted
without special tokens, as for ``completion``.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional

from aiohttp import ClientResponse

from inference_perf.apis import InferenceAPIData, InferenceInfo, StreamedResponseMetrics, UnaryResponseMetrics
from inference_perf.apis.request_phase import report_server_request_id
from inference_perf.apis.response_errors import EmptyResponseError, InBandError, in_band_error
from inference_perf.apis.streaming_parser import parse_sse_stream
from inference_perf.config import APIConfig, APIType
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer

# Handed to the stream parser for every token event, so it keeps one arrival time per
# token. The token's own text cannot be: it is "" for a token that ends inside a
# multi-byte character, and the EOS is special.
_TOKEN_EVENT = "token"


@dataclass
class GenerateStreamState:
    # Text of each non-special token so far, in order.
    texts: List[str] = field(default_factory=list)
    # The last event's details: stop reason and token counts.
    details: Optional[Mapping[str, object]] = None


def read_token_event(event: Mapping[str, object], state: GenerateStreamState) -> Optional[str]:
    """_TOKEN_EVENT for an event that carries a generated token, else None.

    Keeps the token's text unless it is special, and the event's details.
    """
    token = event.get("token")
    if not isinstance(token, dict):
        return None
    text = token.get("text")
    if isinstance(text, str) and not token.get("special"):
        state.texts.append(text)
    details = event.get("details")
    if isinstance(details, dict):
        state.details = details
    return _TOKEN_EVENT


def server_usage(prompt_tokens: object, completion_tokens: object) -> Optional[Dict[str, object]]:
    """TGI's token counts under the OpenAI usage keys the reports read, or None without either.

    ``details.generated_tokens`` counts every generated token, the EOS included. The
    prompt count is ``details.input_length`` on a stream and the ``x-prompt-tokens``
    header of /generate.
    """
    counts = (("prompt_tokens", prompt_tokens), ("completion_tokens", completion_tokens))
    usage: Dict[str, object] = {key: value for key, value in counts if isinstance(value, int) and not isinstance(value, bool)}
    return usage or None


def finish_reason(details: Optional[Mapping[str, object]]) -> Optional[str]:
    """``details.finish_reason`` (``length``, ``eos_token`` or ``stop_sequence``), or None."""
    reason = details.get("finish_reason") if details is not None else None
    return reason if isinstance(reason, str) and reason else None


def _header_count(response: ClientResponse, name: str) -> Optional[int]:
    value = response.headers.get(name)
    return int(value) if isinstance(value, str) and value.isdigit() else None


class TGIGenerateAPIData(InferenceAPIData):
    prompt: str
    max_tokens: int = 0
    model_response: str = ""
    # Set when the body is built: a streamed request goes to /generate_stream.
    stream: bool = False

    def get_api_type(self) -> APIType:
        return APIType.TGIGenerate

    def get_route(self) -> str:
        return "/generate_stream" if self.stream else "/generate"

    def _resolve_prompt_tokens(self, usage: Optional[Dict[str, object]], tokenizer: CustomTokenizer) -> int:
        # The server's count when it reports one, as for completions.
        prompt_tokens = usage.get("prompt_tokens") if usage else None
        if isinstance(prompt_tokens, int):
            return prompt_tokens
        return tokenizer.count_tokens(self.prompt)

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        # /generate serves the model the server was started with and takes no model field. TGI has no
        # ignore_eos, so a response can stop at EOS before max_new_tokens.
        if self.max_tokens == 0:
            self.max_tokens = max_tokens
        self.stream = streaming
        return {"inputs": self.prompt, "parameters": {"max_new_tokens": self.max_tokens, "details": True}}

    def requested_max_tokens(self, payload: Mapping[str, object]) -> Optional[int]:
        parameters = payload.get("parameters")
        if not isinstance(parameters, Mapping):
            return None
        value = parameters.get("max_new_tokens")
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        if config.streaming:
            state = GenerateStreamState()

            def extract(event: Mapping[str, object]) -> Optional[str]:
                return read_token_event(event, state)

            parsed = await parse_sse_stream(response, extract_content=extract)
            details = state.details
            usage = server_usage(details.get("input_length"), details.get("generated_tokens")) if details is not None else None
            # TGI rejects max_new_tokens 0, so a generation streams at least one token.
            if not parsed.chunk_times:
                raise EmptyResponseError(parsed.raw_content)
            self.model_response = "".join(state.texts)
            return InferenceInfo(
                request_metrics=RequestMetrics(text=Text(input_tokens=self._resolve_prompt_tokens(usage, tokenizer))),
                response_metrics=StreamedResponseMetrics(
                    response_chunks=parsed.response_chunks,
                    chunk_times=parsed.chunk_times,
                    # The visible text, counted as for completion; the EOS is in the timeline only.
                    output_tokens=tokenizer.count_tokens(self.model_response, add_special_tokens=False),
                    # One arrival time per token event, so the report keeps them and checks their
                    # number against details.generated_tokens exactly.
                    output_token_times=parsed.chunk_times,
                    token_ids_returned=True,
                    server_usage=usage,
                    finish_reason=finish_reason(details),
                ),
                lora_adapter=lora_adapter,
                extra_info={"raw_response": parsed.raw_content},
            )

        data = await response.json()
        report_server_request_id(data)
        # A 200 whose body is an error payload is that error, not a success.
        if (error_payload := in_band_error(data)) is not None:
            raise InBandError(error_payload)
        details = data.get("details")
        if not isinstance(details, dict):
            details = None
        usage = server_usage(
            _header_count(response, "x-prompt-tokens"), details.get("generated_tokens") if details is not None else None
        )
        output_text = data.get("generated_text")
        if not isinstance(output_text, str):
            output_text = ""
        if not output_text and usage is None:
            raise EmptyResponseError()
        # The visible text, counted as for completion. details.generated_tokens, the EOS included, is the server's count.
        output_len = tokenizer.count_tokens(output_text, add_special_tokens=False)
        self.model_response = output_text
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=self._resolve_prompt_tokens(usage, tokenizer))),
            response_metrics=UnaryResponseMetrics(
                output_tokens=output_len, server_usage=usage, finish_reason=finish_reason(details)
            ),
            lora_adapter=lora_adapter,
        )
