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
import math
from enum import Enum
from typing import Any, List, Optional, Tuple

from inference_perf.config.common import StrictBaseModel
from pydantic import Field, NonNegativeInt, model_validator


def parse_slo_header_value(value: str) -> Optional[float]:
    """The threshold in an SLO header, in ``slo_unit``; None for ``default``.

    Raises ValueError for anything that is not a positive, finite number.
    """
    if value == "default":
        return None
    threshold = float(value)
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError(f"not a positive number: {value}")
    return threshold


class APIType(Enum):
    Completion = "completion"
    Chat = "chat"
    AnthropicMessages = "anthropic_messages"
    Responses = "responses"
    Embeddings = "embeddings"
    Rerank = "rerank"
    SGLangGenerate = "sglang_generate"
    OllamaGenerate = "ollama_generate"
    OllamaChat = "ollama_chat"
    AudioTranscription = "audio_transcription"
    AudioTranslation = "audio_translation"
    VLLMGenerate = "vllm_generate"
    VLLMGenerativeScoring = "vllm_generative_scoring"
    TGIGenerate = "tgi_generate"
    Pooling = "pooling"
    KServeV2Infer = "kserve_v2_infer"
    KServeV2Generate = "kserve_v2_generate"


class EmbeddingsEncodingFormat(Enum):
    FLOAT = "float"
    BASE64 = "base64"


class ResponseFormatType(Enum):
    JSON_SCHEMA = "json_schema"
    JSON_OBJECT = "json_object"


class ResponseFormat(StrictBaseModel):
    """Configuration for structured output via response_format parameter.

    See vLLM docs: https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html
    """

    type: ResponseFormatType = Field(
        default=ResponseFormatType.JSON_SCHEMA, description="Structured output mode: a full JSON schema or any JSON object."
    )
    name: str = Field(default="structured_output", description="Name given to the JSON schema in the request payload.")
    json_schema: Optional[dict[str, Any]] = Field(
        default=None, description="JSON schema the model output must conform to when type is 'json_schema'."
    )

    def to_api_format(self) -> dict[str, Any]:
        """Convert to the format expected by vLLM/OpenAI API."""
        if self.type == ResponseFormatType.JSON_OBJECT:
            return {"type": "json_object"}
        # json_schema type
        return {
            "type": "json_schema",
            "json_schema": {
                "name": self.name,
                "schema": self.json_schema,
            },
        }


class EmbeddingsConfig(StrictBaseModel):
    """Request options for the embeddings API (type 'embeddings')."""

    batch_size: int = Field(default=1, ge=1, description="Number of input strings sent in each embeddings request.")
    dimensions: Optional[int] = Field(
        default=None, gt=0, description="Embedding size requested from the server. Unset uses the model's default."
    )
    encoding_format: Optional[EmbeddingsEncodingFormat] = Field(
        default=None, description="Format of the returned embeddings: 'float' or 'base64'. Unset uses the server's default."
    )


class RerankConfig(StrictBaseModel):
    """Request options for the rerank API (type 'rerank')."""

    document_count: int = Field(default=10, ge=1, description="Number of documents scored against the query in each request.")
    route: str = Field(default="/v1/rerank", description="Request path for the rerank endpoint.")
    query_field: str = Field(default="query", description="Request field name carrying the query text.")
    documents_field: str = Field(
        default="documents", description="Request field name carrying the list of candidate documents."
    )
    top_n: Optional[int] = Field(
        default=None,
        ge=0,
        description="Optional top_n sent to the server to limit the number of results returned. 0 means all results.",
    )

    @model_validator(mode="after")
    def validate_field_names(self) -> "RerankConfig":
        if not self.route.startswith("/"):
            raise ValueError("route must be non-empty and start with '/'")
        if not self.query_field:
            raise ValueError("query_field must not be empty")
        if not self.documents_field:
            raise ValueError("documents_field must not be empty")
        if self.query_field == self.documents_field:
            raise ValueError("query_field and documents_field must differ")
        if self.query_field in ("model", "top_n") or self.documents_field in ("model", "top_n"):
            raise ValueError("query_field and documents_field may not be 'model' or 'top_n'")
        return self


class ResponsesConfig(StrictBaseModel):
    """Request options for the Responses API (type 'responses')."""

    stateful: bool = Field(
        default=False,
        description="Experimental: chain each session's turns on the server (this key may change until #765 settles). A turn sends store true, previous_response_id and only its own message, instead of the whole conversation. Requires data.type shared_prefix with enable_multi_turn_chat. Not valid with server.type mock.",
    )


class KServeV2DataType(Enum):
    """Tensor datatypes defined by the KServe Open Inference Protocol v2."""

    BOOL = "BOOL"
    UINT8 = "UINT8"
    UINT16 = "UINT16"
    UINT32 = "UINT32"
    UINT64 = "UINT64"
    INT8 = "INT8"
    INT16 = "INT16"
    INT32 = "INT32"
    INT64 = "INT64"
    FP16 = "FP16"
    FP32 = "FP32"
    FP64 = "FP64"
    BF16 = "BF16"
    BYTES = "BYTES"


_KSERVE_V2_PROMPT_INPUT_DATATYPES = frozenset(
    {
        KServeV2DataType.BYTES,
        KServeV2DataType.INT32,
        KServeV2DataType.INT64,
        KServeV2DataType.UINT32,
        KServeV2DataType.UINT64,
    }
)


class KServeV2InferConfig(StrictBaseModel):
    """Request options for KServe v2 HTTP inference (type 'kserve_v2_infer')."""

    input_name: str = Field(
        default="text_input",
        min_length=1,
        description="Name of the primary input tensor sent in the KServe v2 'inputs' list.",
    )
    input_datatype: KServeV2DataType = Field(
        default=KServeV2DataType.BYTES,
        description="KServe v2 datatype of the primary input tensor: 'BYTES' for text or an integer type ('INT32', 'INT64', 'UINT32', 'UINT64') for token IDs.",
    )
    output_name: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Optional output tensor name requested in 'outputs' and read from the response. Unset reads the first output tensor.",
    )
    output_datatype: Optional[KServeV2DataType] = Field(
        default=None,
        description="Optional expected KServe v2 datatype of the output tensor. When set, responses with another datatype fail validation.",
    )
    model_version: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Optional model version segment sent to /v2/models/{model}/versions/{version}/infer.",
    )
    max_tokens_input_name: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Optional name of an extra scalar INT32 input tensor carrying max_tokens (e.g. Triton TensorRT-LLM).",
    )
    parameters: Optional[dict[str, object]] = Field(
        default=None,
        description="Optional top-level KServe v2 request 'parameters' object merged into every infer payload.",
    )

    @model_validator(mode="after")
    def validate_config(self) -> "KServeV2InferConfig":
        if self.input_datatype not in _KSERVE_V2_PROMPT_INPUT_DATATYPES:
            raise ValueError(
                f"kserve_v2_infer.input_datatype '{self.input_datatype.value}' is not supported for text prompts: "
                "use 'BYTES' for text or one of INT32, INT64, UINT32, UINT64 for token IDs"
            )
        if self.max_tokens_input_name is not None and self.max_tokens_input_name == self.input_name:
            raise ValueError("kserve_v2_infer.max_tokens_input_name must differ from input_name")
        if self.model_version is not None and "/" in self.model_version:
            raise ValueError("kserve_v2_infer.model_version must not contain '/'")
        return self


class KServeV2GenerateConfig(StrictBaseModel):
    """Request options for Triton's KServe v2 generate endpoints (type 'kserve_v2_generate')."""

    model_version: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Optional model version segment sent to /v2/models/{model}/versions/{version}/generate[_stream].",
    )
    parameters: Optional[dict[str, object]] = Field(
        default=None,
        description="Optional extra fields merged into the request 'parameters' object.",
    )

    @model_validator(mode="after")
    def validate_config(self) -> "KServeV2GenerateConfig":
        if self.model_version is not None and "/" in self.model_version:
            raise ValueError("kserve_v2_generate.model_version must not contain '/'")
        return self


class VLLMGenerativeScoringConfig(StrictBaseModel):
    """Request options for vLLM's generative scoring API (type 'vllm_generative_scoring')."""

    item_count: int = Field(default=10, ge=1, description="Number of items scored against the query in each request.")
    label_token_ids: List[NonNegativeInt] = Field(
        min_length=1,
        description="Token ids whose next-token probabilities score each item; the score is the first one's. vLLM requires at least one.",
    )


class AsyncPollingConfig(StrictBaseModel):
    """Experimental polling options for asynchronous 202-Accepted enqueue endpoints."""

    poll_url_template: str = Field(
        default="/v1/requests/{id}",
        description="Relative URL path (joined to server.base_url) polled after a 202 response, with '{id}' replaced by the request ID.",
    )
    id_json_field: str = Field(
        default="id",
        min_length=1,
        description="Dot-separated JSON field in the 202 response body carrying the request ID.",
    )
    poll_interval_sec: float = Field(
        default=0.5,
        gt=0.0,
        description="Seconds between GET status polls while the server answers 202.",
    )

    @model_validator(mode="after")
    def validate_config(self) -> "AsyncPollingConfig":
        if "{id}" not in self.poll_url_template:
            raise ValueError("poll_url_template must contain '{id}'")
        if not self.poll_url_template.startswith("/"):
            raise ValueError("poll_url_template must start with '/'")
        return self


# API types that return a single JSON body with no generated text, and so can
# neither stream nor constrain output to a schema.
_NO_GENERATION_API_TYPES = (APIType.Embeddings, APIType.Rerank, APIType.VLLMGenerativeScoring, APIType.Pooling)
# Audio multipart endpoints: non-streaming in v1, and OpenAI's audio
# response_format is a format string rather than a JSON-schema object.
_AUDIO_API_TYPES = (APIType.AudioTranscription, APIType.AudioTranslation)


class APIConfig(StrictBaseModel):
    type: APIType = Field(
        default=APIType.Completion,
        description=(
            "API endpoint to benchmark: text completion, chat completion, Anthropic messages, Responses, "
            "embeddings, rerank, vLLM's /generative_scoring, vLLM's /pooling (experimental: its output fields may change "
            "until #1219 settles), SGLang's native /generate, Ollama's native /api/generate or /api/chat, "
            "audio transcription or audio translation, vLLM's /inference/v1/generate with token IDs, "
            "TGI's native /generate and /generate_stream (experimental: TGI is in maintenance mode upstream), "
            "KServe v2 /v2/models/{model}/infer, or Triton KServe v2 /v2/models/{model}/generate and /generate_stream."
        ),
    )
    streaming: bool = Field(
        default=False, description="Stream responses instead of waiting for the full response. Enables TTFT and TPOT metrics."
    )
    headers: Optional[dict[str, str]] = Field(default=None, description="Additional HTTP headers to send with every request.")
    slo_unit: Optional[str] = Field(
        default=None, description="Time unit for SLO header values: 's', 'ms' or 'us'. Defaults to 'ms'."
    )
    slo_tpot_header: Optional[str] = Field(
        default=None,
        description="Request header carrying the per-request TPOT SLO threshold. Defaults to 'x-slo-tpot-<slo_unit>'.",
    )
    slo_ttft_header: Optional[str] = Field(
        default=None,
        description="Request header carrying the per-request TTFT SLO threshold. Defaults to 'x-slo-ttft-<slo_unit>'.",
    )
    slo_request_latency_header: Optional[str] = Field(
        default=None,
        description="Request header carrying the per-request end-to-end latency or deadline SLO threshold. Defaults to 'x-slo-request-latency-<slo_unit>'.",
    )
    async_polling: Optional[AsyncPollingConfig] = Field(
        default=None,
        description="Experimental: async 202-Accepted enqueue and GET status polling options (config keys may change until #800 and #909 settle).",
    )
    response_format: Optional[ResponseFormat] = Field(
        default=None, description="Structured output settings sent as the 'response_format' request parameter."
    )
    embeddings: Optional[EmbeddingsConfig] = Field(
        default=None, description="Embeddings request options. Only valid when type is 'embeddings'."
    )
    rerank: Optional[RerankConfig] = Field(
        default=None, description="Rerank request options. Only valid when type is 'rerank'."
    )
    responses: Optional[ResponsesConfig] = Field(
        default=None, description="Responses request options. Only valid when type is 'responses'."
    )
    vllm_generative_scoring: Optional[VLLMGenerativeScoringConfig] = Field(
        default=None,
        description="Generative scoring request options. Required when type is 'vllm_generative_scoring' and only valid then.",
    )
    kserve_v2_infer: Optional[KServeV2InferConfig] = Field(
        default=None,
        description="KServe v2 infer request options (tensor names, datatypes, model version). Only valid when type is 'kserve_v2_infer'.",
    )
    kserve_v2_generate: Optional[KServeV2GenerateConfig] = Field(
        default=None,
        description="Triton KServe v2 generate request options (model version, extra parameters). Only valid when type is 'kserve_v2_generate'.",
    )
    session_id_header_key: Optional[str] = Field(
        default=None, description="Header used to send the session ID with each request in multi-turn benchmarks."
    )
    clean_tool_schemas: bool = Field(
        default=False,
        description="Rewrite tool parameter schemas into the subset strict servers accept (e.g. vLLM with xgrammar): drop keys such as 'default' and 'title', collapse anyOf/oneOf, coerce object-valued additionalProperties to false. Changes the prompt; use only when the server rejects the recorded schemas.",
    )
    return_token_ids: bool = Field(
        default=False,
        description="Ask the server for the token ids of each streamed chunk (vLLM 'return_token_ids') and build the token timeline from them instead of re-tokenizing the text. Makes the client/server token count check exact, tool turns included. Streaming chat and completion only. A server that does not know the field may reject the request.",
    )
    # Response header carrying a server-assigned session token (e.g. x-session-token
    # from the llm-d-router session affinity plugin). When set, the token received in
    # a session's response is echoed as a request header on subsequent requests of
    # the same session so the router can maintain session affinity.
    session_token_header_key: Optional[str] = Field(
        default=None,
        description="Response header carrying a server-assigned session token, replayed as a request header on later requests of the same session to keep router session affinity.",
    )

    @model_validator(mode="after")
    def validate_no_generation_options(self) -> "APIConfig":
        if self.type in _NO_GENERATION_API_TYPES or self.type in _AUDIO_API_TYPES or self.type == APIType.KServeV2Infer:
            if self.streaming:
                raise ValueError(f"streaming is not supported for the {self.type.value} API")
            if self.response_format is not None:
                raise ValueError(f"response_format is not supported for the {self.type.value} API")
        # SGLang's /generate and vLLM's /inference/v1/generate take structured output inside sampling_params
        # and TGI's as parameters.grammar, not as response_format, which vLLM's route would ignore.
        if (
            self.type in (APIType.SGLangGenerate, APIType.VLLMGenerate, APIType.TGIGenerate, APIType.KServeV2Generate)
            and self.response_format is not None
        ):
            raise ValueError(f"response_format is not supported for the {self.type.value} API")
        # Ollama's /api routes take structured output as a top-level format field, not as response_format.
        if self.type in (APIType.OllamaGenerate, APIType.OllamaChat) and self.response_format is not None:
            raise ValueError(f"response_format is not supported for the {self.type.value} API")
        # /v1/responses takes structured output as text.format, which is not mapped yet.
        if self.type == APIType.Responses and self.response_format is not None:
            raise ValueError("response_format is not supported for the responses API")
        if self.return_token_ids:
            if self.type not in (APIType.Chat, APIType.Completion):
                raise ValueError(f"return_token_ids is not supported for the {self.type.value} API")
            # a unary response has no token timeline to build
            if not self.streaming:
                raise ValueError("return_token_ids requires streaming")
        if self.async_polling is not None and self.streaming:
            raise ValueError("streaming is not supported when async_polling is configured")
        if self.type != APIType.Embeddings and self.embeddings is not None:
            raise ValueError("embeddings options are only valid when type is 'embeddings'")
        if self.type != APIType.Rerank and self.rerank is not None:
            raise ValueError("rerank options are only valid when type is 'rerank'")
        if self.type != APIType.Responses and self.responses is not None:
            raise ValueError("responses options are only valid when type is 'responses'")
        # /generative_scoring rejects a request without label_token_ids, and no default fits every model.
        if self.type == APIType.VLLMGenerativeScoring and self.vllm_generative_scoring is None:
            raise ValueError("vllm_generative_scoring.label_token_ids is required when type is 'vllm_generative_scoring'")
        if self.type != APIType.VLLMGenerativeScoring and self.vllm_generative_scoring is not None:
            raise ValueError("vllm_generative_scoring options are only valid when type is 'vllm_generative_scoring'")
        if self.type != APIType.KServeV2Infer and self.kserve_v2_infer is not None:
            raise ValueError("kserve_v2_infer options are only valid when type is 'kserve_v2_infer'")
        if self.type != APIType.KServeV2Generate and self.kserve_v2_generate is not None:
            raise ValueError("kserve_v2_generate options are only valid when type is 'kserve_v2_generate'")
        return self

    def slo_headers(self) -> List[Tuple[str, str]]:
        """Each per-request SLO threshold with the lower-cased name of the header that carries it."""
        unit = self.slo_unit or "ms"
        return [
            ("TTFT", (self.slo_ttft_header or f"x-slo-ttft-{unit}").lower()),
            ("TPOT", (self.slo_tpot_header or f"x-slo-tpot-{unit}").lower()),
            ("request latency", (self.slo_request_latency_header or f"x-slo-request-latency-{unit}").lower()),
        ]

    @model_validator(mode="after")
    def validate_slo_header_values(self) -> "APIConfig":
        # api.headers go out with every request, so a bad SLO value would be dropped with a warning on every request.
        labels = {header: label for label, header in self.slo_headers()}
        for name, value in (self.headers or {}).items():
            label = labels.get(name.lower())
            if label is None:
                continue
            try:
                parse_slo_header_value(value)
            except ValueError:
                raise ValueError(
                    f"api.headers {name}: invalid {label} SLO value {value!r}; expected a positive number or 'default'"
                ) from None
        return self
