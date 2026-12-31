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
"""vLLM's /inference/v1/generate route: token ids in, token ids out (#971).

The prompt goes as ``token_ids`` and each choice comes back as ``token_ids``,
so neither side tokenizes text and the client counts tokens by counting ids.
A streamed chunk carries the ids generated since the previous chunk. When the
request asks for it, a last chunk with no choices carries ``usage``.
"""

from typing import List, Mapping, Optional

from aiohttp import ClientResponse

from inference_perf.apis import InferenceAPIData, InferenceInfo, StreamedResponseMetrics, UnaryResponseMetrics
from inference_perf.apis.request_phase import report_server_request_id
from inference_perf.apis.response_errors import EmptyResponseError, InBandError, InvalidResponseError, in_band_error
from inference_perf.apis.streaming_parser import finish_reason_of, parse_sse_stream
from inference_perf.config import APIConfig, APIType
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer

# What a chunk with token ids counts as for parse_sse_stream, which records a chunk in chunk_times and
# response_chunks only when it has content. A chunk of this route has ids and no text. The first-token signal
# does not depend on it: the parser sends that on the first chunk that carries token ids.
_TOKEN_IDS_CONTENT = "token_ids"


class TokenIdsMissingError(InvalidResponseError):
    """``usage`` counts generated tokens, but none came back as token ids.

    A server or proxy that answers this route with text only, for example. As a success it would record zero
    output tokens, with no returned ids to check the server's count against.
    """

    def __init__(self, completion_tokens: int, raw_content: str = "") -> None:
        super().__init__(f"200 response with {completion_tokens} completion tokens in usage and no token_ids", raw_content)


def _completion_tokens(usage: Optional[Mapping[str, object]]) -> int:
    """``usage.completion_tokens`` when it is an int, otherwise 0."""
    value = usage.get("completion_tokens") if usage else None
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def generated_token_ids(body: Mapping[str, object]) -> List[int]:
    """The generated token ids in a response body or a stream chunk, over all its choices."""
    choices = body.get("choices")
    if not isinstance(choices, list):
        return []
    token_ids: List[int] = []
    for choice in choices:
        ids = choice.get("token_ids") if isinstance(choice, dict) else None
        if isinstance(ids, list):
            token_ids.extend(ids)
    return token_ids


class VLLMGenerateAPIData(InferenceAPIData):
    # The prompt as token ids, sent as they are.
    token_ids: List[int]
    max_tokens: int = 0
    # The token ids the server generated, in order.
    model_response_ids: List[int] = []

    def get_api_type(self) -> APIType:
        return APIType.VLLMGenerate

    def get_route(self) -> str:
        return "/inference/v1/generate"

    def _resolve_prompt_tokens(self, usage: Optional[Mapping[str, object]]) -> int:
        # The server's count when it reports one, as for completions. Otherwise the ids sent.
        prompt_tokens = usage.get("prompt_tokens") if usage else None
        if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool):
            return prompt_tokens
        return len(self.token_ids)

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        if self.max_tokens == 0:
            self.max_tokens = max_tokens
        return {
            "model": effective_model_name,
            "token_ids": self.token_ids,
            # The route takes the output length and ignore_eos inside sampling_params. detokenize is off, as in
            # vLLM's own client for this route: the response carries ids only, so nobody reads decoded text.
            "sampling_params": {"max_tokens": self.max_tokens, "ignore_eos": ignore_eos, "detokenize": False},
            "stream": streaming,
            **({"stream_options": {"include_usage": True}} if streaming else {}),
        }

    def requested_max_tokens(self, payload: Mapping[str, object]) -> Optional[int]:
        sampling_params = payload.get("sampling_params")
        if not isinstance(sampling_params, Mapping):
            return None
        value = sampling_params.get("max_tokens")
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def requested_ignore_eos(self, payload: Mapping[str, object]) -> Optional[bool]:
        sampling_params = payload.get("sampling_params")
        if not isinstance(sampling_params, Mapping):
            return None
        value = sampling_params.get("ignore_eos")
        return value if isinstance(value, bool) else None

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        if config.streaming:
            token_ids: List[int] = []

            def extract(chunk: Mapping[str, object]) -> Optional[str]:
                new = generated_token_ids(chunk)
                token_ids.extend(new)
                return _TOKEN_IDS_CONTENT if new else None

            parsed = await parse_sse_stream(response, extract_content=extract)
            # A stream with neither token ids nor usage is not a generation.
            if not token_ids and parsed.server_usage is None:
                raise EmptyResponseError(parsed.raw_content)
            # Nor is one whose usage counts tokens that came back without ids.
            if not token_ids and (completion_tokens := _completion_tokens(parsed.server_usage)):
                raise TokenIdsMissingError(completion_tokens, parsed.raw_content)
            self.model_response_ids = token_ids
            return InferenceInfo(
                request_metrics=RequestMetrics(text=Text(input_tokens=self._resolve_prompt_tokens(parsed.server_usage))),
                response_metrics=StreamedResponseMetrics(
                    response_chunks=parsed.response_chunks,
                    chunk_times=parsed.chunk_times,
                    output_tokens=len(token_ids),
                    # One arrival time per returned id, so the report has no text to re-tokenize.
                    output_token_times=parsed.token_id_times,
                    token_ids_returned=bool(parsed.token_id_times),
                    server_usage=parsed.server_usage,
                    finish_reason=parsed.finish_reason,
                ),
                lora_adapter=lora_adapter,
                extra_info={"raw_response": parsed.raw_content},
            )

        body = await response.json()
        report_server_request_id(body)
        # A 200 whose body is an error payload is that error, not a success.
        if (error_payload := in_band_error(body)) is not None:
            raise InBandError(error_payload)
        if not isinstance(body, dict):
            raise EmptyResponseError()
        usage = body.get("usage")
        if not isinstance(usage, dict):
            usage = None
        token_ids = generated_token_ids(body)
        # A body with neither token ids nor usage is not a generation.
        if not token_ids and usage is None:
            raise EmptyResponseError()
        if not token_ids and (completion_tokens := _completion_tokens(usage)):
            raise TokenIdsMissingError(completion_tokens)
        self.model_response_ids = token_ids
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=self._resolve_prompt_tokens(usage))),
            response_metrics=UnaryResponseMetrics(
                output_tokens=len(token_ids), server_usage=usage, finish_reason=finish_reason_of(body)
            ),
            lora_adapter=lora_adapter,
        )
