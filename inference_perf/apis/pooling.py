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
"""vLLM's /pooling route (#975).

/pooling returns the model's raw pooled output: for each input, one vector for a
sequence-level pooling task (embed, classify) or one per input token for a
token-level one (token_embed, token_classify). The vectors themselves are not
kept. Each request records how many came back and how long each is, and, with
no generated tokens, only its latency is reported.
"""

from typing import List, Optional, Tuple

from aiohttp import ClientResponse

from inference_perf.apis import InferenceAPIData, InferenceInfo, UnaryResponseMetrics
from inference_perf.apis.request_phase import report_server_request_id
from inference_perf.apis.response_errors import InBandError, in_band_error
from inference_perf.config import APIConfig, APIType
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer


class PoolingResponseMetrics(UnaryResponseMetrics):
    # Vectors in the response: one per input for a sequence-level task, one per input token for a token-level one.
    vector_count: int = 0
    # Values in each vector. None when the response has none, has a base64 string or has vectors of different lengths.
    vector_size: Optional[int] = None


def vector_shape(entries: object) -> Tuple[int, Optional[int]]:
    """How many vectors a /pooling response's ``data`` list holds, and their common length.

    Each entry's ``data`` is one vector, or a list of vectors (one per token).
    """
    vectors: List[object] = []
    if isinstance(entries, list):
        for entry in entries:
            output = entry.get("data") if isinstance(entry, dict) else None
            if isinstance(output, list) and output and all(isinstance(row, list) for row in output):
                vectors.extend(output)
            elif output is not None:
                vectors.append(output)
    sizes = {len(vector) if isinstance(vector, list) else None for vector in vectors}
    return len(vectors), sizes.pop() if len(sizes) == 1 else None


class PoolingAPIData(InferenceAPIData):
    input: str

    def get_api_type(self) -> APIType:
        return APIType.Pooling

    def get_route(self) -> str:
        return "/pooling"

    def _resolve_prompt_tokens(self, server_usage: object, tokenizer: CustomTokenizer) -> int:
        """Input tokens as reported by the server, falling back to client-side tokenization."""
        prompt_tokens = server_usage.get("prompt_tokens") if isinstance(server_usage, dict) else None
        if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool):
            return prompt_tokens
        return tokenizer.count_tokens(self.input)

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        # max_tokens, ignore_eos and streaming only apply to generation; a pooling
        # request generates nothing, so they are not sent. Without a task the server
        # runs the model's own pooling task, the only one it accepts.
        return {"model": effective_model_name, "input": self.input}

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        data = await response.json()
        report_server_request_id(data)
        # A 200 whose body is an error payload is that error, not a success.
        if (error_payload := in_band_error(data)) is not None:
            raise InBandError(error_payload)
        server_usage = data.get("usage")
        vector_count, vector_size = vector_shape(data.get("data"))
        # With no generated tokens there are no token timestamps, so TTFT, TPOT and
        # ITL stay unset in the reports.
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=self._resolve_prompt_tokens(server_usage, tokenizer))),
            response_metrics=PoolingResponseMetrics(
                output_tokens=0, server_usage=server_usage, vector_count=vector_count, vector_size=vector_size
            ),
            lora_adapter=lora_adapter,
        )
