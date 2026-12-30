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
"""OpenAI-compatible audio transcription and translation endpoints.

Implements ``/v1/audio/transcriptions`` and ``/v1/audio/translations`` on the
current ``InferenceAPIData`` base (#960), kept structured for migration onto
``OpenAIEndpointShape`` (#909) and the workload record layer (#798).
"""

from typing import Dict, List, Optional

from aiohttp import ClientResponse
from pydantic import Field

from inference_perf.apis.base import InferenceAPIData, InferenceInfo, MultipartFile, UnaryResponseMetrics
from inference_perf.apis.request_phase import report_server_request_id
from inference_perf.apis.response_errors import InBandError, in_band_error
from inference_perf.apis.unary_response import AudioTranscriptionResponse
from inference_perf.config import APIConfig, APIType
from inference_perf.mediagen.audio import materialize_audio
from inference_perf.payloads import Audios, AudioSpecUnion, RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer

_INPUT_TOKEN_USAGE_KEYS = ("prompt_tokens", "input_tokens")


def _extract_int_usage(server_usage: Optional[Dict[str, object]], keys: tuple[str, ...]) -> Optional[int]:
    """Return the first integer token count found under ``keys`` in ``server_usage``."""
    if not server_usage:
        return None
    for key in keys:
        value = server_usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


class _AudioEndpointAPIData(InferenceAPIData):
    """Shared request/response handling for multipart audio-to-text endpoints."""

    audio: AudioSpecUnion
    # Populated when to_multipart_files materializes wire bytes; excluded so
    # metrics only live on RequestMetrics, not duplicated on the input object.
    realized_audio: Optional[Audios] = Field(default=None, exclude=True)

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        # Text form fields only (no binary audio bytes, so OTel and per-request
        # logs stay compact). max_tokens, ignore_eos and streaming do not apply.
        return {"model": effective_model_name}

    def to_multipart_files(self) -> List[MultipartFile]:
        materialized = materialize_audio(self.audio)
        self.realized_audio = Audios(count=1, instances=[materialized.metrics])
        return [
            MultipartFile(
                field="file",
                filename=materialized.filename,
                content=materialized.content,
                content_type=materialized.content_type,
            )
        ]

    def parse_response_body(
        self,
        body: object,
        tokenizer: CustomTokenizer,
        lora_adapter: Optional[str] = None,
    ) -> InferenceInfo:
        """Pure response parser, kept free of ``aiohttp`` for #909 migration."""
        # A 200 whose body is an error payload is that error, not a success.
        if (error_payload := in_band_error(body)) is not None:
            raise InBandError(error_payload)
        parsed = AudioTranscriptionResponse.model_validate(body)
        server_usage = parsed.usage
        input_tokens = _extract_int_usage(server_usage, _INPUT_TOKEN_USAGE_KEYS) or 0
        # Generated transcript text is a continuation, not a sequence start, so
        # count without prepending special tokens. Empty string is valid for
        # silent or VAD-filtered clips and yields 0 tokens.
        output_tokens = tokenizer.count_tokens(parsed.text, add_special_tokens=False) if parsed.text else 0
        audio_metrics = self.realized_audio
        if audio_metrics is None:
            audio_metrics = Audios(count=1, instances=[materialize_audio(self.audio).metrics])
        return InferenceInfo(
            request_metrics=RequestMetrics(
                text=Text(input_tokens=input_tokens),
                audio=audio_metrics,
            ),
            response_metrics=UnaryResponseMetrics(
                output_tokens=output_tokens,
                server_usage=server_usage,
            ),
            lora_adapter=lora_adapter,
        )

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        body: object = await response.json()
        report_server_request_id(body)
        return self.parse_response_body(body, tokenizer, lora_adapter=lora_adapter)


class AudioTranscriptionAPIData(_AudioEndpointAPIData):
    """Multipart request for ``POST /v1/audio/transcriptions``."""

    def get_api_type(self) -> APIType:
        return APIType.AudioTranscription

    def get_route(self) -> str:
        return "/v1/audio/transcriptions"


class AudioTranslationAPIData(_AudioEndpointAPIData):
    """Multipart request for ``POST /v1/audio/translations``."""

    def get_api_type(self) -> APIType:
        return APIType.AudioTranslation

    def get_route(self) -> str:
        return "/v1/audio/translations"
