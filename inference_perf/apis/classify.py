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
"""Text classification with one probability vector per input."""

from typing import Annotated, Optional

from aiohttp import ClientResponse
from pydantic import Field

from inference_perf.apis.base import InferenceAPIData, InferenceInfo, UnaryResponseMetrics
from inference_perf.apis.response_errors import InBandError, InvalidResponseError, in_band_error
from inference_perf.apis.unary_response import ClassifyResponse
from inference_perf.config import APIConfig, APIType
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer


class ClassifyAPIData(InferenceAPIData):
    # An empty text is still one input. Only an empty batch has no inputs.
    input: str | Annotated[list[str], Field(min_length=1)]

    @classmethod
    def from_texts(cls, texts: list[str]) -> "ClassifyAPIData":
        """Send a single text as a string and a batch as an array."""
        return cls(input=texts[0] if len(texts) == 1 else texts)

    def get_api_type(self) -> APIType:
        return APIType.Classify

    def get_route(self) -> str:
        return "/classify"

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        return {"model": effective_model_name, "input": self.input}

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        body: object = await response.json()
        if (error_payload := in_band_error(body)) is not None:
            raise InBandError(error_payload)

        parsed = ClassifyResponse.model_validate(body)
        texts = [self.input] if isinstance(self.input, str) else self.input
        results = sorted(parsed.data, key=lambda result: result.index)
        if [result.index for result in results] != list(range(len(texts))):
            raise InvalidResponseError("Expected one classification result per input")

        # Reports use the first non-null count to identify server usage. Only
        # adjust the parsed copy, leaving the original response intact.
        usage = parsed.usage
        prompt_tokens: Optional[int] = None
        if usage is not None:
            for key in ("prompt_tokens", "input_tokens"):
                value = usage.get(key)
                if type(value) is int and value >= 0:
                    prompt_tokens = value
                    break
                usage.pop(key, None)
            # Predictions never contribute output tokens or per-token latency.
            for key in ("completion_tokens", "output_tokens"):
                if usage.get(key) not in (None, 0):
                    usage[key] = 0
        if prompt_tokens is None:
            prompt_tokens = sum(tokenizer.count_tokens(text) for text in texts)

        # Probabilities stay in the raw response. Prediction labels are distinct
        # from the workload labels used to group requests in the reports.
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=prompt_tokens)),
            response_metrics=UnaryResponseMetrics(output_tokens=0, server_usage=usage),
            extra_info={"classification_labels": [result.label for result in results]},
            lora_adapter=lora_adapter,
        )
