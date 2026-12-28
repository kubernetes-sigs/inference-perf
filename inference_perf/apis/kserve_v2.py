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
"""KServe Open Inference Protocol v2 HTTP endpoints (#967).

- KServeV2InferAPIData posts named tensors to /v2/models/{model}/infer
  (or /v2/models/{model}/versions/{version}/infer), served by Triton and TGI.
- KServeV2GenerateAPIData posts text_input and parameters to
  Triton's /v2/models/{model}/generate or /generate_stream extension.
"""

from typing import Dict, List, Mapping, Optional
from urllib.parse import quote

from aiohttp import ClientResponse

from inference_perf.apis.base import InferenceAPIData, InferenceInfo, StreamedResponseMetrics, UnaryResponseMetrics
from inference_perf.apis.response_errors import EmptyResponseError, InBandError, InvalidResponseError, in_band_error
from inference_perf.apis.streaming_parser import parse_sse_stream
from inference_perf.config.apis.config import (
    APIConfig,
    APIType,
    KServeV2DataType,
    KServeV2GenerateConfig,
    KServeV2InferConfig,
)
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer

_INTEGER_INPUT_DATATYPES = frozenset(
    {
        KServeV2DataType.INT32,
        KServeV2DataType.INT64,
        KServeV2DataType.UINT32,
        KServeV2DataType.UINT64,
    }
)


def is_integer_input_datatype(datatype: KServeV2DataType) -> bool:
    """Return True when the configured KServe v2 input datatype carries integer token IDs."""
    return datatype in _INTEGER_INPUT_DATATYPES


def build_kserve_v2_route(model_name: str, action: str, model_version: Optional[str] = None) -> str:
    """Build a KServe v2 model route with URL-encoded model and version path segments."""
    encoded_model = quote(model_name, safe="")
    if model_version:
        encoded_version = quote(model_version, safe="")
        return f"/v2/models/{encoded_model}/versions/{encoded_version}/{action}"
    return f"/v2/models/{encoded_model}/{action}"


def extract_generate_stream_text(data: Mapping[str, object]) -> Optional[str]:
    """Extract the text delta from a Triton /generate_stream SSE JSON chunk."""
    text = data.get("text_output")
    return text if isinstance(text, str) and text else None


def _finish_reason_from_body(data: Mapping[str, object]) -> Optional[str]:
    reason = data.get("finish_reason")
    return reason if isinstance(reason, str) and reason else None


class KServeV2InferAPIData(InferenceAPIData):
    """KServe v2 POST /v2/models/{model}/infer request and response adapter."""

    prompt: str
    prompt_token_ids: Optional[List[int]] = None
    max_tokens: int = 0
    input_name: str = "text_input"
    input_datatype: KServeV2DataType = KServeV2DataType.BYTES
    output_name: Optional[str] = None
    output_datatype: Optional[KServeV2DataType] = None
    model_version: Optional[str] = None
    max_tokens_input_name: Optional[str] = None
    extra_parameters: Optional[Dict[str, object]] = None
    model_name: str = ""
    model_response: str = ""

    @classmethod
    def from_prompt(
        cls,
        prompt: str,
        max_tokens: int = 0,
        options: Optional[KServeV2InferConfig] = None,
        prompt_token_ids: Optional[List[int]] = None,
    ) -> "KServeV2InferAPIData":
        cfg = options or KServeV2InferConfig()
        return cls(
            prompt=prompt,
            prompt_token_ids=prompt_token_ids,
            max_tokens=max_tokens,
            input_name=cfg.input_name,
            input_datatype=cfg.input_datatype,
            output_name=cfg.output_name,
            output_datatype=cfg.output_datatype,
            model_version=cfg.model_version,
            max_tokens_input_name=cfg.max_tokens_input_name,
            extra_parameters=dict(cfg.parameters) if cfg.parameters is not None else None,
        )

    def get_api_type(self) -> APIType:
        return APIType.KServeV2Infer

    def get_route(self) -> str:
        return build_kserve_v2_route(self.model_name, "infer", self.model_version)

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        self.model_name = effective_model_name
        if self.max_tokens == 0:
            self.max_tokens = max_tokens

        inputs: List[Dict[str, object]] = []
        if self.input_datatype == KServeV2DataType.BYTES:
            inputs.append(
                {
                    "name": self.input_name,
                    "shape": [1],
                    "datatype": KServeV2DataType.BYTES.value,
                    "data": [self.prompt],
                }
            )
        elif is_integer_input_datatype(self.input_datatype):
            if self.prompt_token_ids is None:
                raise ValueError(f"prompt_token_ids is required when input_datatype is '{self.input_datatype.value}'")
            inputs.append(
                {
                    "name": self.input_name,
                    "shape": [1, len(self.prompt_token_ids)],
                    "datatype": self.input_datatype.value,
                    "data": list(self.prompt_token_ids),
                }
            )
        else:
            raise ValueError(f"Unsupported KServe v2 input_datatype '{self.input_datatype.value}' for text prompts")

        if self.max_tokens_input_name:
            inputs.append(
                {
                    "name": self.max_tokens_input_name,
                    "shape": [1],
                    "datatype": KServeV2DataType.INT32.value,
                    "data": [self.max_tokens],
                }
            )

        payload: RequestBody = {"inputs": inputs}
        if self.output_name:
            payload["outputs"] = [{"name": self.output_name}]
        if self.extra_parameters:
            payload["parameters"] = dict(self.extra_parameters)
        return payload

    def requested_max_tokens(self, payload: Mapping[str, object]) -> Optional[int]:
        if self.max_tokens_input_name:
            inputs = payload.get("inputs")
            if isinstance(inputs, list):
                for tensor in inputs:
                    if isinstance(tensor, Mapping) and tensor.get("name") == self.max_tokens_input_name:
                        data = tensor.get("data")
                        if isinstance(data, list) and data:
                            val = data[0]
                            if isinstance(val, int) and not isinstance(val, bool):
                                return val
        parameters = payload.get("parameters")
        if isinstance(parameters, Mapping):
            val = parameters.get("max_tokens")
            if isinstance(val, int) and not isinstance(val, bool):
                return val
        return None

    def requested_ignore_eos(self, payload: Mapping[str, object]) -> Optional[bool]:
        parameters = payload.get("parameters")
        if isinstance(parameters, Mapping):
            val = parameters.get("ignore_eos")
            if isinstance(val, bool):
                return val
        return None

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        data = await response.json()
        if (error_payload := in_band_error(data)) is not None:
            raise InBandError(error_payload)
        if not isinstance(data, dict):
            raise EmptyResponseError()

        outputs = data.get("outputs")
        if not isinstance(outputs, list) or not outputs:
            raise EmptyResponseError()

        selected: Optional[Mapping[str, object]] = None
        if self.output_name is not None:
            for item in outputs:
                if isinstance(item, Mapping) and item.get("name") == self.output_name:
                    selected = item
                    break
            if selected is None:
                raise InvalidResponseError(f"KServe v2 response missing requested output tensor '{self.output_name}'")
        else:
            first = outputs[0]
            if not isinstance(first, Mapping):
                raise EmptyResponseError()
            selected = first

        actual_datatype = selected.get("datatype")
        if self.output_datatype is not None and actual_datatype != self.output_datatype.value:
            raise InvalidResponseError(
                f"KServe v2 output tensor datatype mismatch: expected '{self.output_datatype.value}', got '{actual_datatype}'"
            )

        tensor_data = selected.get("data")
        if not isinstance(tensor_data, list):
            raise InvalidResponseError("KServe v2 output tensor missing 'data' list")

        prompt_tokens = (
            len(self.prompt_token_ids) if self.prompt_token_ids is not None else tokenizer.count_tokens(self.prompt)
        )

        output_tokens = 0
        if actual_datatype == KServeV2DataType.BYTES.value:
            text_parts = [part for part in tensor_data if isinstance(part, str)]
            output_text = "".join(text_parts)
            self.model_response = output_text
            if output_text:
                output_tokens = tokenizer.count_tokens(output_text, add_special_tokens=False)

        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=prompt_tokens)),
            response_metrics=UnaryResponseMetrics(output_tokens=output_tokens),
            lora_adapter=lora_adapter,
        )


class KServeV2GenerateAPIData(InferenceAPIData):
    """Triton KServe v2 POST /v2/models/{model}/generate and /generate_stream adapter."""

    prompt: str
    max_tokens: int = 0
    model_version: Optional[str] = None
    extra_parameters: Optional[Dict[str, object]] = None
    model_name: str = ""
    model_response: str = ""
    stream: bool = False

    @classmethod
    def from_prompt(
        cls,
        prompt: str,
        max_tokens: int = 0,
        options: Optional[KServeV2GenerateConfig] = None,
    ) -> "KServeV2GenerateAPIData":
        cfg = options or KServeV2GenerateConfig()
        return cls(
            prompt=prompt,
            max_tokens=max_tokens,
            model_version=cfg.model_version,
            extra_parameters=dict(cfg.parameters) if cfg.parameters is not None else None,
        )

    def get_api_type(self) -> APIType:
        return APIType.KServeV2Generate

    def get_route(self) -> str:
        action = "generate_stream" if self.stream else "generate"
        return build_kserve_v2_route(self.model_name, action, self.model_version)

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        self.model_name = effective_model_name
        self.stream = streaming
        if self.max_tokens == 0:
            self.max_tokens = max_tokens

        params: Dict[str, object] = dict(self.extra_parameters) if self.extra_parameters else {}
        params["max_tokens"] = self.max_tokens
        if ignore_eos:
            params.setdefault("ignore_eos", True)
        if streaming:
            params["stream"] = True
        return {"text_input": self.prompt, "parameters": params}

    def requested_max_tokens(self, payload: Mapping[str, object]) -> Optional[int]:
        parameters = payload.get("parameters")
        if not isinstance(parameters, Mapping):
            return None
        val = parameters.get("max_tokens")
        return val if isinstance(val, int) and not isinstance(val, bool) else None

    def requested_ignore_eos(self, payload: Mapping[str, object]) -> Optional[bool]:
        parameters = payload.get("parameters")
        if not isinstance(parameters, Mapping):
            return None
        val = parameters.get("ignore_eos")
        return val if isinstance(val, bool) else None

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        prompt_tokens = tokenizer.count_tokens(self.prompt)

        if config.streaming:
            parsed = await parse_sse_stream(response, extract_generate_stream_text)
            if not parsed.output_text and parsed.server_usage is None:
                raise EmptyResponseError(parsed.raw_content)
            self.model_response = parsed.output_text
            output_tokens = tokenizer.count_tokens(self.model_response, add_special_tokens=False)
            return InferenceInfo(
                request_metrics=RequestMetrics(text=Text(input_tokens=prompt_tokens)),
                response_metrics=StreamedResponseMetrics(
                    output_tokens=output_tokens,
                    chunk_times=parsed.chunk_times,
                    output_token_times=parsed.chunk_times,
                    response_chunks=parsed.response_chunks,
                    server_usage=parsed.server_usage,
                    finish_reason=parsed.finish_reason,
                ),
                lora_adapter=lora_adapter,
                extra_info={"raw_response": parsed.raw_content},
            )

        data = await response.json()
        if (error_payload := in_band_error(data)) is not None:
            raise InBandError(error_payload)
        if not isinstance(data, dict):
            raise EmptyResponseError()

        output_text = data.get("text_output")
        if not isinstance(output_text, str) or not output_text:
            raise EmptyResponseError()

        self.model_response = output_text
        output_tokens = tokenizer.count_tokens(output_text, add_special_tokens=False)
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=prompt_tokens)),
            response_metrics=UnaryResponseMetrics(
                output_tokens=output_tokens,
                finish_reason=_finish_reason_from_body(data),
            ),
            lora_adapter=lora_adapter,
        )
