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
"""vLLM's /generative_scoring route (#976).

A query is scored against a list of items with a generative model. vLLM builds
one prompt per item, the query followed by the item, runs one decode step on
each, and returns per item the probability of the first of the request's label
token ids. The response is one score per item and no text, so, as for rerank,
only request latency is reported.

``usage`` is kept as sent, and vLLM counts one completion token per item, its
decode step. With ``report.request_lifecycle.use_server_output_tokens: true``
the reports read that count as the output tokens, so NTPOT is the request
latency divided by the items scored, and the output token rates and the BR v0.2
``output_length`` count scored items. With the flag off (the default) the
output is 0 tokens and NTPOT is unset.
"""

from typing import Dict, List, Optional

from aiohttp import ClientResponse

from inference_perf.apis import InferenceAPIData, InferenceInfo, UnaryResponseMetrics
from inference_perf.apis.request_phase import report_server_request_id
from inference_perf.apis.response_errors import EmptyResponseError, InBandError, in_band_error
from inference_perf.config import APIConfig, APIType, VLLMGenerativeScoringConfig
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer


class VLLMGenerativeScoringAPIData(InferenceAPIData):
    query: str
    items: List[str]
    # Token ids whose next-token probabilities score each item. The score is the first one's.
    label_token_ids: List[int]

    @classmethod
    def from_query_and_items(
        cls, query: str, items: List[str], options: Optional[VLLMGenerativeScoringConfig]
    ) -> "VLLMGenerativeScoringAPIData":
        """Build a request scoring `items` against `query` by the configured label token ids."""
        if not items:
            raise ValueError("a generative scoring request needs at least one item")
        if options is None:
            raise ValueError("vllm_generative_scoring.label_token_ids is required when type is 'vllm_generative_scoring'")
        return cls(query=query, items=items, label_token_ids=options.label_token_ids)

    def get_api_type(self) -> APIType:
        return APIType.VLLMGenerativeScoring

    def get_route(self) -> str:
        return "/generative_scoring"

    def _count_prompt_tokens(self, tokenizer: CustomTokenizer) -> int:
        # vLLM tokenizes the query with special tokens and each item without, and sums
        # the lengths of the per-item prompts, so the query counts once per item.
        query_tokens = tokenizer.count_tokens(self.query)
        return sum(query_tokens + tokenizer.count_tokens(item, add_special_tokens=False) for item in self.items)

    def _resolve_prompt_tokens(self, server_usage: Optional[Dict[str, object]], tokenizer: CustomTokenizer) -> int:
        """Input tokens as reported by the server, falling back to client-side tokenization."""
        prompt_tokens = server_usage.get("prompt_tokens") if server_usage is not None else None
        if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool):
            return prompt_tokens
        return self._count_prompt_tokens(tokenizer)

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        # max_tokens, ignore_eos and streaming only apply to generation; the server runs
        # a single decode step per item whatever they are, so they are not sent.
        return {
            "model": effective_model_name,
            "query": self.query,
            "items": self.items,
            "label_token_ids": self.label_token_ids,
        }

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        data = await response.json()
        report_server_request_id(data)
        # A 200 whose body is an error payload is that error, not a success.
        if (error_payload := in_band_error(data)) is not None:
            raise InBandError(error_payload)
        if not isinstance(data, dict):
            raise EmptyResponseError()
        server_usage = data.get("usage")
        if not isinstance(server_usage, dict):
            server_usage = None
        # A body with neither scores nor usage is not a scoring response.
        if not data.get("data") and server_usage is None:
            raise EmptyResponseError()
        # The scores are not kept: only latency and token counts are measured. With
        # no generated text there are no token timestamps, so TTFT, TPOT and ITL stay
        # unset in the reports.
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=self._resolve_prompt_tokens(server_usage, tokenizer))),
            response_metrics=UnaryResponseMetrics(output_tokens=0, server_usage=server_usage),
            lora_adapter=lora_adapter,
        )
