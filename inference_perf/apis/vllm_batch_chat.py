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
"""One non-streaming chat request with one indexed choice per conversation."""

from typing import Annotated, Optional

from aiohttp import ClientResponse
from pydantic import BaseModel, Field, StrictInt

from inference_perf.apis.base import CompletionMetrics, InferenceAPIData, InferenceInfo, UnaryResponseMetrics
from inference_perf.apis.chat import ChatMessage, count_generated_tokens, count_message_tokens, reasoning_field
from inference_perf.apis.response_errors import EmptyResponseError, InBandError, InvalidResponseError, in_band_error
from inference_perf.apis.unary_response import ChatChoice
from inference_perf.config import APIConfig, APIType
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer


class _BatchChoice(ChatChoice):
    index: StrictInt
    finish_reason: Optional[str] = None


class _BatchResponse(BaseModel):
    choices: list[_BatchChoice]
    usage: Optional[dict[str, object]] = None


class VLLMBatchChatAPIData(InferenceAPIData):
    conversations: list[Annotated[list[ChatMessage], Field(min_length=1)]] = Field(min_length=1)
    max_tokens: int = 0

    def get_api_type(self) -> APIType:
        return APIType.VLLMBatchChat

    def get_route(self) -> str:
        return "/v1/chat/completions/batch"

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        if streaming:
            raise ValueError("streaming is not supported for the vllm_batch_chat API")
        return {
            "model": effective_model_name,
            "messages": [[message.to_dict() for message in conversation] for conversation in self.conversations],
            "max_tokens": self.max_tokens or max_tokens,
            "ignore_eos": ignore_eos,
            "stream": False,
        }

    def on_completion(self, info: InferenceInfo) -> None:
        # The mock client skips response parsing and generates no text.
        metrics = info.response_metrics
        if isinstance(metrics, UnaryResponseMetrics) and metrics.completions is None:
            metrics.completions = [CompletionMetrics(index=i, output_tokens=0) for i in range(len(self.conversations))]

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        body = await response.json()
        if (error_payload := in_band_error(body)) is not None:
            raise InBandError(error_payload)
        data = _BatchResponse.model_validate(body)
        expected = len(self.conversations)
        if len(data.choices) != expected:
            raise InvalidResponseError(f"Expected {expected} batch chat choices, received {len(data.choices)}")
        by_index: dict[int, _BatchChoice] = {}
        for choice in data.choices:
            if not 0 <= choice.index < expected:
                raise InvalidResponseError(f"Batch chat choice index {choice.index} is outside [0, {expected})")
            if choice.index in by_index:
                raise InvalidResponseError(f"Duplicate batch chat choice index {choice.index}")
            by_index[choice.index] = choice

        # Tokenizing joined replies can merge tokens across conversation boundaries.
        completions: list[CompletionMetrics] = []
        for index in range(expected):
            choice = by_index[index]
            content = choice.message.content
            reasoning = reasoning_field(choice.message.model_extra or {})
            # Usage covers the whole batch. It cannot tell us which replies generated tokens.
            if not content and not reasoning and data.usage is None:
                raise EmptyResponseError()
            completions.append(
                CompletionMetrics(
                    index=choice.index,
                    output_tokens=count_generated_tokens(tokenizer, content or "", reasoning or ""),
                    finish_reason=choice.finish_reason,
                )
            )

        # vLLM sums usage over the batch. Keep it once, alongside the client-side total.
        usage = data.usage
        prompt_tokens = usage.get("prompt_tokens") if usage is not None else None
        if not isinstance(prompt_tokens, int) or isinstance(prompt_tokens, bool) or prompt_tokens < 0:
            prompt_tokens = sum(count_message_tokens(tokenizer, conversation) for conversation in self.conversations)
            # The report treats either input key as evidence that the server supplied the count.
            if usage is not None:
                usage = {key: value for key, value in usage.items() if key not in ("prompt_tokens", "input_tokens")}
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=prompt_tokens)),
            response_metrics=UnaryResponseMetrics(
                completions=completions,
                output_tokens=sum(completion.output_tokens for completion in completions),
                server_usage=usage,
            ),
            lora_adapter=lora_adapter,
        )
