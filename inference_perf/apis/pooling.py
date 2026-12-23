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
"""vLLM's /pooling route (#975, #1219).

/pooling returns the model's raw pooled output for each input: one vector for a
sequence-level task (embed, classify), one per input token for a token-level one
(token_embed, token_classify), or a tensor of any rank. The values are not kept
and base64 strings are not decoded. Each request records how many outputs came
back, their shapes when the response states them, how many values and payload
bytes they hold, and the encoding it asked for. With no generated tokens, only
latency is reported.
"""

import math
from typing import Dict, List, Mapping, Optional, TypedDict

from aiohttp import ClientResponse

from inference_perf.apis import InferenceAPIData, InferenceInfo, UnaryResponseMetrics
from inference_perf.apis.response_errors import InBandError, in_band_error
from inference_perf.config import APIConfig, APIType, PoolingConfig, PoolingEmbedDType, PoolingEncodingFormat
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer

# Bytes per value of each embed_dtype, as vLLM encodes them (EMBED_DTYPES in vllm/utils/serial_utils.py).
# None is the server's default, float32.
EMBED_DTYPE_BYTES: Dict[Optional[PoolingEmbedDType], int] = {
    None: 4,
    PoolingEmbedDType.FLOAT32: 4,
    PoolingEmbedDType.FLOAT16: 2,
    PoolingEmbedDType.BFLOAT16: 2,
    PoolingEmbedDType.FP8_E4M3: 1,
    PoolingEmbedDType.FP8_E5M2: 1,
}


class _Record(TypedDict, total=False):
    """The PoolingResponseMetrics fields a body yields; what it does not state stays unset."""

    outputs: int
    shapes: List[List[int]]
    elements: int
    bytes: int


class PoolingResponseMetrics(UnaryResponseMetrics):
    # Outputs in the response, one per input.
    outputs: int = 0
    # Each output's shape, when the response states it: float values do, base64 strings do not.
    shapes: Optional[List[List[int]]] = None
    # Values across all outputs.
    elements: Optional[int] = None
    # Size of the encoded tensors, as decoded base64. None for float values.
    bytes: Optional[int] = None
    # encoding_format and embed_dtype as requested. None is the server's default.
    encoding: Optional[str] = None
    embed_dtype: Optional[str] = None


def nested_shape(value: object) -> Optional[List[int]]:
    """Shape of nested lists, from the first element at each level: [[1, 2], [3, 4], [5, 6]] -> [3, 2].

    vLLM writes each output with ``tolist()``, so every level is as long as its first element.
    None for a value that is not a list.
    """
    shape: List[int] = []
    while isinstance(value, list):
        shape.append(len(value))
        if not value:
            break
        value = value[0]
    return shape or None


def base64_decoded_size(text: str) -> int:
    """Bytes a padded base64 string decodes to, from its length: 'AACAPwAAAEA=' (12 chars, 1 pad) -> 8."""
    return len(text) * 3 // 4 - (len(text) - len(text.rstrip("=")))


class PoolingAPIData(InferenceAPIData):
    input: str
    # None leaves these out of the request so the server uses its defaults.
    encoding_format: Optional[PoolingEncodingFormat] = None
    embed_dtype: Optional[PoolingEmbedDType] = None

    @classmethod
    def from_text(cls, text: str, options: Optional[PoolingConfig]) -> "PoolingAPIData":
        """A request for `text` with the configured options."""
        options = options or PoolingConfig()
        return cls(input=text, encoding_format=options.encoding_format, embed_dtype=options.embed_dtype)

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
        return {
            "model": effective_model_name,
            "input": self.input,
            **({"encoding_format": self.encoding_format.value} if self.encoding_format is not None else {}),
            **({"embed_dtype": self.embed_dtype.value} if self.embed_dtype is not None else {}),
        }

    def _json_record(self, data: Mapping[str, object]) -> _Record:
        """The record of a 'float' or 'base64' body, from the JSON already parsed."""
        entries = data.get("data")
        items = [entry.get("data") for entry in entries if isinstance(entry, dict)] if isinstance(entries, list) else []
        outputs = [item for item in items if item is not None]
        strings = [output for output in outputs if isinstance(output, str)]
        shapes = [shape for output in outputs if (shape := nested_shape(output)) is not None]
        if outputs and len(strings) == len(outputs):
            size = sum(base64_decoded_size(string) for string in strings)
            return {"outputs": len(outputs), "elements": size // EMBED_DTYPE_BYTES[self.embed_dtype], "bytes": size}
        if outputs and len(shapes) == len(outputs):
            return {"outputs": len(outputs), "shapes": shapes, "elements": sum(math.prod(shape) for shape in shapes)}
        return {"outputs": len(outputs)}

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        data = await response.json()
        # A 200 whose body is an error payload is that error, not a success.
        if (error_payload := in_band_error(data)) is not None:
            raise InBandError(error_payload)
        server_usage = data.get("usage")
        # With no generated tokens there are no token timestamps, so TTFT, TPOT and
        # ITL stay unset in the reports.
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=self._resolve_prompt_tokens(server_usage, tokenizer))),
            response_metrics=PoolingResponseMetrics(
                output_tokens=0,
                server_usage=server_usage,
                encoding=self.encoding_format.value if self.encoding_format is not None else None,
                embed_dtype=self.embed_dtype.value if self.embed_dtype is not None else None,
                **self._json_record(data),
            ),
            lora_adapter=lora_adapter,
        )
